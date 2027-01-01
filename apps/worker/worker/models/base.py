from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from invoice_schema import ModelName, UnifiedExtractionResult

OcrEngineName = Literal["paddle", "rapid"]
StageCallback = Callable[[str], None]


class ModelAdapter(ABC):
    """Unified interface implemented by all 4 fine-tuned model adapters."""

    name: ModelName
    version: str
    ocr_engine: OcrEngineName

    @abstractmethod
    def load(self) -> None:
        """Lazily load model weights into memory."""

    @abstractmethod
    def predict(
        self,
        page_paths: list[Path],
        *,
        document_id: str,
        on_stage: StageCallback | None = None,
    ) -> UnifiedExtractionResult:
        """Run inference on rendered page images and return normalized unified JSON."""
