from __future__ import annotations

import os
from pathlib import Path

from invoice_schema import ModelName

from worker.models.base import ModelAdapter
from worker.models.gemma4 import Gemma4Adapter
from worker.models.layoutlmv3 import LayoutLMv3Adapter
from worker.models.qwen3vl import Qwen3VLAdapter
from worker.models.yolov8x import Yolov8xAdapter

DEFAULT_WEIGHTS_ROOT = Path(os.getenv("MODEL_WEIGHTS_DIR", "model weight"))


def create_adapter(
    model_name: ModelName,
    *,
    weights_root: Path | None = None,
) -> ModelAdapter:
    """Instantiate one of the 4 fine-tuned model adapters (lazy-loaded on first predict)."""
    root = weights_root or DEFAULT_WEIGHTS_ROOT
    if model_name == "yolov8x":
        return Yolov8xAdapter(root / "Yolov8x" / "best.pt")
    if model_name == "layoutlmv3":
        return LayoutLMv3Adapter(
            weights_path=root / "LayoutLMv3" / "model.bin",
            label_config_path=root / "LayoutLMv3" / "label_config.json",
        )
    if model_name == "gemma4":
        return Gemma4Adapter(root / "Gemma4" / "final_adapter_v1")
    if model_name == "qwen3vl":
        return Qwen3VLAdapter(root / "Qwen3VL" / "final_adapter")
    raise ValueError(f"Unknown model: {model_name}")
