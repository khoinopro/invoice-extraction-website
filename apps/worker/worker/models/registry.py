from __future__ import annotations

import os
from pathlib import Path

from invoice_schema import ModelName

from worker.models.base import ModelAdapter
from worker.models.gemma4 import Gemma4Adapter
from worker.models.layoutlmv3 import LayoutLMv3Adapter
from worker.models.qwen3vl import Qwen3VLAdapter
from worker.models.yolov8x import Yolov8xAdapter
from worker.pipeline.ocr import PaddleOcrEngine, RapidOcrEngine

DEFAULT_WEIGHTS_ROOT = Path(os.getenv("MODEL_WEIGHTS_DIR", "model weight"))

_ADAPTER_CACHE: dict[tuple[ModelName, Path], ModelAdapter] = {}
_PADDLE_OCR: PaddleOcrEngine | None = None
_RAPID_OCR: RapidOcrEngine | None = None


def create_adapter(
    model_name: ModelName,
    *,
    weights_root: Path | None = None,
) -> ModelAdapter:
    """Instantiate one of the 4 fine-tuned model adapters (lazy-loaded on first predict)."""
    global _PADDLE_OCR, _RAPID_OCR
    root = weights_root or DEFAULT_WEIGHTS_ROOT
    if model_name == "yolov8x":
        if _PADDLE_OCR is None:
            _PADDLE_OCR = PaddleOcrEngine()
        return Yolov8xAdapter(root / "Yolov8x" / "best.pt", ocr=_PADDLE_OCR)
    if model_name == "layoutlmv3":
        if _PADDLE_OCR is None:
            _PADDLE_OCR = PaddleOcrEngine()
        return LayoutLMv3Adapter(
            weights_path=root / "LayoutLMv3" / "model.bin",
            label_config_path=root / "LayoutLMv3" / "label_config.json",
            ocr=_PADDLE_OCR,
        )
    if model_name == "gemma4":
        if _RAPID_OCR is None:
            _RAPID_OCR = RapidOcrEngine()
        return Gemma4Adapter(root / "Gemma4" / "final_adapter_v1", ocr=_RAPID_OCR)
    if model_name == "qwen3vl":
        if _RAPID_OCR is None:
            _RAPID_OCR = RapidOcrEngine()
        return Qwen3VLAdapter(root / "Qwen3VL" / "final_adapter", ocr=_RAPID_OCR)
    raise ValueError(f"Unknown model: {model_name}")


def get_cached_adapter(
    model_name: ModelName,
    *,
    weights_root: Path | None = None,
) -> ModelAdapter:
    """Return a cached adapter instance so weights and OCR stay warm across jobs."""
    root = (weights_root or DEFAULT_WEIGHTS_ROOT).resolve()
    key = (model_name, root)
    adapter = _ADAPTER_CACHE.get(key)
    if adapter is None:
        adapter = create_adapter(model_name, weights_root=root)
        _ADAPTER_CACHE[key] = adapter
    return adapter
