from __future__ import annotations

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

from worker.models.base import ModelAdapter
from worker.models.vlm_common import (
    FOUR_PASS_SPECS,
    IMAGE_MAX_PIXELS_CANDIDATES,
    make_repetition_stopping_criteria,
    merge_four_pass_docile,
    refine_docile_bboxes_with_ocr,
    try_parse_json,
)
from worker.pipeline.ocr import OcrEngine, RapidOcrEngine

QWEN3VL_BASE_MODEL_ID = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"


class Qwen3VLAdapter(ModelAdapter):
    """Fine-tuned Qwen3-VL-8B LoRA adapter (4-pass compact + RapidOCR bbox refinement)."""

    name = "qwen3vl"
    version = "final_adapter"
    ocr_engine = "rapid"

    def __init__(
        self,
        adapter_dir: Path,
        *,
        base_model_id: str = QWEN3VL_BASE_MODEL_ID,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.adapter_dir = adapter_dir
        self.base_model_id = base_model_id
        self._ocr: OcrEngine = ocr or RapidOcrEngine()
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen3VLForConditionalGeneration,
        )

        bnb_cfg = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.base_model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        self._model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(str(self.adapter_dir))  # type: ignore[no-untyped-call]
        if hasattr(self._processor, "tokenizer") and self._processor.tokenizer is not None:
            self._processor.tokenizer.padding_side = "left"

    def _run_four_passes_batched(self, page_path: Path) -> dict[str, dict[str, Any]] | None:
        """Run all 4 compact passes in a single GPU batch (returns None on OOM for fallback)."""
        import torch

        try:
            with Image.open(page_path) as img:
                pil_img = img.convert("RGB")

            texts: list[str] = []
            max_pixels = IMAGE_MAX_PIXELS_CANDIDATES[0]
            for _, prompt, _ in FOUR_PASS_SPECS:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(page_path), "max_pixels": max_pixels},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                texts.append(
                    self._processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

            inputs = self._processor(
                images=[[pil_img] for _ in FOUR_PASS_SPECS],
                text=texts,
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)
            prompt_len = int(inputs["input_ids"].shape[1])

            gen_cfg = deepcopy(self._model.generation_config)
            gen_cfg.max_new_tokens = max(toks for _, _, toks in FOUR_PASS_SPECS)
            gen_cfg.do_sample = False
            gen_cfg.repetition_penalty = 1.12
            gen_cfg.use_cache = True

            with torch.no_grad():
                out_ids = self._model.generate(**inputs, generation_config=gen_cfg)

            results: dict[str, dict[str, Any]] = {}
            for idx, (pass_name, _, _) in enumerate(FOUR_PASS_SPECS):
                decoded = self._processor.decode(
                    out_ids[idx][prompt_len:],
                    skip_special_tokens=True,
                )
                results[pass_name] = try_parse_json(decoded)
            return results
        except (torch.cuda.OutOfMemoryError, ValueError):
            torch.cuda.empty_cache()
            return None

    def _run_pass(self, page_path: Path, prompt: str, max_new_tokens: int) -> dict[str, Any]:
        import torch
        from transformers import StoppingCriteriaList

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
                    text=[chat_text],
                    padding=True,
                    return_tensors="pt",
                ).to(self._model.device)
                prompt_len = int(inputs["input_ids"].shape[1])

                gen_cfg = deepcopy(self._model.generation_config)
                gen_cfg.max_new_tokens = max_new_tokens
                gen_cfg.do_sample = False
                gen_cfg.repetition_penalty = 1.12
                gen_cfg.use_cache = True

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
    ) -> UnifiedExtractionResult:
        self.load()
        t0 = time.perf_counter()
        all_fields: list[dict[str, Any]] = []
        all_items: list[dict[str, Any]] = []
        page_w, page_h = 1275.0, 1650.0

        for page_no, page_path in enumerate(page_paths, start=1):
            with Image.open(page_path) as img:
                rgb = img.convert("RGB")
                page_w, page_h = float(rgb.width), float(rgb.height)
                img_np = np.array(rgb, dtype=np.uint8)

            pass_outputs = self._run_four_passes_batched(page_path)
            if pass_outputs is None:
                pass_outputs = {}
                for pass_name, prompt, max_toks in FOUR_PASS_SPECS:
                    pass_outputs[pass_name] = self._run_pass(page_path, prompt, max_toks)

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

        latency_ms = int((time.perf_counter() - t0) * 1000)
        unified = from_docile(
            {"field_extractions": all_fields, "line_item_extractions": all_items},
            document_id=document_id,
            model="qwen3vl",
            model_version=self.version,
            page_width=page_w,
            page_height=page_h,
            latency_ms=latency_ms,
        )
        normalized = normalize_result(unified)
        normalized.warnings = validate_extraction(normalized)
        return normalized
