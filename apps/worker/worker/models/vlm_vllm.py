from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from PIL import Image

from worker.models.base import StageCallback
from worker.models.vlm_common import (
    FOUR_PASS_SPECS,
    IMAGE_MAX_PIXELS_CANDIDATES,
    try_parse_json,
)
from worker.pipeline.tracing import SpanRecorder


def _resize_for_vlm(img: Image.Image, max_pixels: int) -> Image.Image:
    """Downscale image preserving aspect ratio if pixel count exceeds max_pixels."""
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / float(w * h))
    new_w = max(64, int(w * scale))
    new_h = max(64, int(h * scale))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


class VllmFourPassRunner:
    """High-throughput vLLM runner using Automatic Prefix Caching across all 4 passes."""

    def __init__(self, merged_model_dir: Path, *, model_label: str) -> None:
        self.merged_model_dir = merged_model_dir
        self.model_label = model_label
        self._llm: Any = None
        self._processor: Any = None

    def load(self) -> None:
        if self._llm is not None:
            return
        from transformers import AutoProcessor
        from vllm import LLM

        model_path = str(self.merged_model_dir)
        self._processor = AutoProcessor.from_pretrained(model_path)  # type: ignore[no-untyped-call]
        self._llm = LLM(
            model=model_path,
            dtype="bfloat16",
            enable_prefix_caching=True,
            max_model_len=8192,
            gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"image": 1},
        )
        print(f"[vllm:{self.model_label}] loaded merged bf16 model with APC", flush=True)

    def run_page(
        self,
        page_path: Path,
        *,
        page_no: int,
        total_pages: int,
        trace: SpanRecorder,
        on_stage: StageCallback | None = None,
    ) -> dict[str, dict[str, Any]]:
        self.load()
        from vllm import SamplingParams

        with Image.open(page_path) as raw_img:
            pil_img = _resize_for_vlm(raw_img.convert("RGB"), IMAGE_MAX_PIXELS_CANDIDATES[0])

        requests: list[dict[str, Any]] = []
        params_list: list[Any] = []
        for _, prompt, max_toks in FOUR_PASS_SPECS:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            chat_prompt = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            requests.append(
                {
                    "prompt": chat_prompt,
                    "multi_modal_data": {"image": pil_img},
                }
            )
            params_list.append(
                SamplingParams(
                    temperature=0.0,
                    repetition_penalty=1.12,
                    max_tokens=max_toks,
                )
            )

        if on_stage:
            on_stage(f"page {page_no}/{total_pages} · vllm 4-pass batch (APC)")

        t0 = time.perf_counter()
        outputs = self._llm.generate(requests, params_list, use_tqdm=False)
        elapsed_s = time.perf_counter() - t0
        elapsed_ms = int(elapsed_s * 1000)

        results: dict[str, dict[str, Any]] = {}
        total_tokens = 0
        for idx, (pass_name, _, max_toks) in enumerate(FOUR_PASS_SPECS):
            out = outputs[idx].outputs[0]
            text = str(out.text)
            n_toks = len(out.token_ids)
            total_tokens += n_toks
            results[pass_name] = try_parse_json(text)
            trace.add(
                f"model.p{page_no}.{pass_name}",
                int(elapsed_ms / len(FOUR_PASS_SPECS)),
                page=page_no,
                tokens=n_toks,
                max_tokens=max_toks,
                backend="vllm_apc",
            )

        tok_per_s = round(total_tokens / elapsed_s, 1) if elapsed_s > 0 else 0.0
        print(
            f"[vllm:{self.model_label}] page={page_no}/{total_pages} "
            f"total_tokens={total_tokens} elapsed={elapsed_s:.1f}s ({tok_per_s} tok/s)",
            flush=True,
        )
        return results
