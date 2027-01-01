from __future__ import annotations

import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from invoice_schema import (
    UnifiedExtractionResult,
    from_docile,
    normalize_result,
    validate_extraction,
)
from PIL import Image

from worker.models.base import ModelAdapter, StageCallback
from worker.models.vlm_common import (
    FOUR_PASS_SPECS,
    IMAGE_MAX_PIXELS_CANDIDATES,
    make_repetition_stopping_criteria,
    merge_four_pass_docile,
    refine_docile_bboxes_with_ocr,
    try_parse_json,
)
from worker.models.vlm_vllm import VllmFourPassRunner
from worker.pipeline.ocr import OcrEngine, RapidOcrEngine
from worker.pipeline.tracing import SpanRecorder

# Explicit HF repo IDs — override local ModelScope cache path in adapter_config.json
GEMMA4_BASE_MODEL_ID = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"
GEMMA4_BF16_MODEL_ID = "unsloth/gemma-4-E4B-it"


class Gemma4Adapter(ModelAdapter):
    """Fine-tuned Gemma4-E4B LoRA adapter (4-pass compact + RapidOCR bbox refinement)."""

    name = "gemma4"
    version = "final_adapter_v1"
    ocr_engine = "rapid"

    def __init__(
        self,
        adapter_dir: Path,
        *,
        base_model_id: str = GEMMA4_BASE_MODEL_ID,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.adapter_dir = adapter_dir
        self.base_model_id = base_model_id
        self._ocr: OcrEngine = ocr or RapidOcrEngine()
        self._model: Any = None
        self._processor: Any = None
        self._vllm: VllmFourPassRunner | None = None

    def _vllm_merged_dir(self) -> Path | None:
        if os.getenv("USE_VLLM", "").strip().lower() not in ("1", "true", "yes"):
            return None
        raw = os.getenv("VLLM_MERGED_DIR", "/vol/merged/gemma4").strip()
        path = Path(raw)
        return path if (path / "config.json").exists() else None

    def load(self) -> None:
        if self._vllm is not None or self._model is not None:
            return
        merged_dir = self._vllm_merged_dir()
        if merged_dir is not None:
            self._vllm = VllmFourPassRunner(merged_dir, model_label="gemma4")
            self._vllm.load()
            self._model = self._vllm
            return
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        from unsloth import FastVisionModel  # noqa: I001 - must precede peft/transformers

        import torch  # noqa: I001
        from peft import PeftModel  # noqa: I001

        use_bf16 = (
            self.base_model_id == GEMMA4_BASE_MODEL_ID
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory >= 22 * 1024**3
        )
        if use_bf16:
            base_model, processor = FastVisionModel.from_pretrained(
                GEMMA4_BF16_MODEL_ID,
                load_in_4bit=False,
                dtype=torch.bfloat16,
            )
            model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
            model = model.merge_and_unload()
            print("[gemma4] loaded bf16 with merged LoRA on >=22GB GPU", flush=True)
        else:
            base_model, processor = FastVisionModel.from_pretrained(
                self.base_model_id,
                load_in_4bit=True,
            )
            model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
            print("[gemma4] loaded 4-bit bnb + LoRA", flush=True)
        FastVisionModel.for_inference(model)
        self._model = model
        self._processor = processor

    def _stop_token_ids(self) -> list[int]:
        tok = getattr(self._processor, "tokenizer", None)
        if tok is None:
            return []
        ids: list[int] = []
        eos = getattr(tok, "eos_token_id", None)
        if isinstance(eos, int):
            ids.append(eos)
        elif isinstance(eos, (list, tuple)):
            ids.extend(int(x) for x in eos if isinstance(x, int))
        vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
        for special in ("<|im_end|>", "<end_of_turn>", "<turn|>"):
            if special in vocab:
                tid = tok.convert_tokens_to_ids(special)
                if isinstance(tid, int) and tid not in ids:
                    ids.append(tid)
        return ids

    def _run_pass(
        self,
        page_path: Path,
        pass_name: str,
        prompt: str,
        max_new_tokens: int,
        *,
        span_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import torch
        from transformers import StoppingCriteriaList

        t_pass = time.perf_counter()
        stop_ids = self._stop_token_ids()
        tok = getattr(self._processor, "tokenizer", None)
        pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None

        for max_pixels in IMAGE_MAX_PIXELS_CANDIDATES:
            try:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(page_path), "max_pixels": max_pixels},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                chat_text = self._processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                with Image.open(page_path) as img:
                    pil_img = img.convert("RGB")
                inputs = self._processor(
                    images=[pil_img],
                    text=chat_text,
                    return_tensors="pt",
                ).to(self._model.device)
                prompt_len = int(inputs["input_ids"].shape[1])

                gen_cfg = deepcopy(self._model.generation_config)
                gen_cfg.max_new_tokens = max_new_tokens
                gen_cfg.do_sample = False
                gen_cfg.repetition_penalty = 1.12
                gen_cfg.use_cache = True
                if stop_ids:
                    gen_cfg.eos_token_id = stop_ids
                if isinstance(pad_id, int):
                    gen_cfg.pad_token_id = pad_id

                stopper = StoppingCriteriaList(
                    [
                        make_repetition_stopping_criteria(
                            prompt_len,
                            check_after=min(128, max_new_tokens),
                        )
                    ]
                )
                with torch.no_grad():
                    out_ids = self._model.generate(
                        **inputs,
                        generation_config=gen_cfg,
                        stopping_criteria=stopper,
                    )
                gen_tokens = out_ids[0][prompt_len:]
                decoded = self._processor.decode(gen_tokens, skip_special_tokens=True)
                elapsed = time.perf_counter() - t_pass
                n_toks = len(gen_tokens)
                tok_per_s = round(n_toks / elapsed, 2) if elapsed > 0 else 0.0
                if span_meta is not None:
                    span_meta["tokens"] = n_toks
                    span_meta["max_tokens"] = max_new_tokens
                    span_meta["tok_per_s"] = tok_per_s
                print(
                    f"[gemma4] pass={pass_name} tokens={n_toks}/{max_new_tokens} "
                    f"elapsed={elapsed:.1f}s ({tok_per_s:.1f} tok/s)",
                    flush=True,
                )
                return try_parse_json(decoded)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
        return {}

    def predict(
        self,
        page_paths: list[Path],
        *,
        document_id: str,
        on_stage: StageCallback | None = None,
    ) -> UnifiedExtractionResult:
        self.load()
        trace = SpanRecorder()
        t0 = time.perf_counter()
        all_fields: list[dict[str, Any]] = []
        all_items: list[dict[str, Any]] = []
        page_w, page_h = 1275.0, 1650.0
        total_pages = len(page_paths)

        for page_no, page_path in enumerate(page_paths, start=1):
            with Image.open(page_path) as img:
                rgb = img.convert("RGB")
                page_w, page_h = float(rgb.width), float(rgb.height)
                img_np = np.array(rgb, dtype=np.uint8)

            if self._vllm is not None:
                pass_outputs = self._vllm.run_page(
                    page_path,
                    page_no=page_no,
                    total_pages=total_pages,
                    trace=trace,
                    on_stage=on_stage,
                )
            else:
                pass_outputs = {}
                for pass_idx, (pass_name, prompt, max_toks) in enumerate(
                    FOUR_PASS_SPECS, start=1
                ):
                    if on_stage:
                        on_stage(
                            f"page {page_no}/{total_pages} · pass {pass_idx}/4 ({pass_name})"
                        )
                    with trace.span(f"model.p{page_no}.{pass_name}", page=page_no) as meta:
                        pass_outputs[pass_name] = self._run_pass(
                            page_path,
                            pass_name,
                            prompt,
                            max_toks,
                            span_meta=meta,
                        )

            if on_stage:
                on_stage(f"page {page_no}/{total_pages} · rapidocr_refine")
            with trace.span(f"model.p{page_no}.rapidocr_refine", page=page_no):
                merged = merge_four_pass_docile(
                    pass_outputs["identity"],
                    pass_outputs["amounts"],
                    pass_outputs["tax_details"],
                    pass_outputs["line_items"],
                    page_no=page_no,
                )
                ocr_words = self._ocr.extract(img_np)
                refined = refine_docile_bboxes_with_ocr(merged, ocr_words)
                all_fields.extend(refined["field_extractions"])
                all_items.extend(refined["line_item_extractions"])

        with trace.span("model.postprocess"):
            latency_ms = int((time.perf_counter() - t0) * 1000)
            unified = from_docile(
                {"field_extractions": all_fields, "line_item_extractions": all_items},
                document_id=document_id,
                model="gemma4",
                model_version=self.version,
                page_width=page_w,
                page_height=page_h,
                latency_ms=latency_ms,
            )
            normalized = normalize_result(unified)
            normalized.warnings = validate_extraction(normalized)
        normalized.meta.timings = list(trace.spans)
        return normalized
