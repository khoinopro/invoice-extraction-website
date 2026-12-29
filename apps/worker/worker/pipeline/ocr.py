from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OcrWord:
    text: str
    bbox: list[float]  # [x0, y0, x1, y1] in image pixel coordinates
    confidence: float


class OcrEngine(ABC):
    """Unified OCR interface (PaddleOCR for YOLO/LayoutLMv3, RapidOCR for VLMs)."""

    name: str

    @abstractmethod
    def extract(self, image_rgb: np.ndarray[Any, Any]) -> list[OcrWord]:
        """Extract words/lines with pixel [x0, y0, x1, y1] bounding boxes."""


class PaddleOcrEngine(OcrEngine):
    """Lazy-loaded PaddleOCR engine (used by YOLOv8x and LayoutLMv3)."""

    name = "paddle"

    def __init__(self, lang: str = "en", use_angle_cls: bool = True) -> None:
        self._lang = lang
        self._use_angle_cls = use_angle_cls
        self._engine: Any = None

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            import inspect
            import os

            os.environ.setdefault("FLAGS_use_mkldnn", "0")
            from paddleocr import PaddleOCR

            params = inspect.signature(PaddleOCR.__init__).parameters
            if "use_textline_orientation" in params:
                # PaddleOCR v3.x API (disable mkldnn to avoid Windows OneDNN PIR bug)
                self._engine = PaddleOCR(
                    lang=self._lang,
                    use_textline_orientation=self._use_angle_cls,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    enable_mkldnn=False,
                )
            else:
                # PaddleOCR v2.x API
                self._engine = PaddleOCR(
                    use_angle_cls=self._use_angle_cls,
                    lang=self._lang,
                    show_log=False,
                    enable_mkldnn=False,
                )
        return self._engine

    def extract(self, image_rgb: np.ndarray[Any, Any]) -> list[OcrWord]:
        ocr = self._ensure_loaded()
        words: list[OcrWord] = []

        if hasattr(ocr, "predict"):
            # PaddleOCR v3.x returns list of OCRResult dicts/objects
            pages = ocr.predict(image_rgb)
            for page in pages or []:
                is_dict = isinstance(page, dict)
                texts = page.get("rec_texts", []) if is_dict else getattr(page, "rec_texts", [])
                scores = page.get("rec_scores", []) if is_dict else getattr(page, "rec_scores", [])
                polys = page.get("rec_polys", []) if is_dict else getattr(page, "rec_polys", [])
                for txt, score, pts in zip(texts, scores, polys, strict=False):
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    words.append(
                        OcrWord(
                            text=str(txt),
                            bbox=[min(xs), min(ys), max(xs), max(ys)],
                            confidence=float(score),
                        )
                    )
            return words

        res = ocr.ocr(image_rgb, cls=self._use_angle_cls)
        if not res or not res[0]:
            return words
        for line in res[0]:
            pts, (txt, score) = line[0], line[1]
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            words.append(
                OcrWord(
                    text=str(txt),
                    bbox=[min(xs), min(ys), max(xs), max(ys)],
                    confidence=float(score),
                )
            )
        return words


class RapidOcrEngine(OcrEngine):
    """Lazy-loaded RapidOCR engine (used by Gemma4 and Qwen3-VL bbox refinement)."""

    name = "rapid"

    def __init__(self) -> None:
        self._engine: Any = None

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract(self, image_rgb: np.ndarray[Any, Any]) -> list[OcrWord]:
        ocr = self._ensure_loaded()
        res, _ = ocr(image_rgb)
        words: list[OcrWord] = []
        if not res:
            return words
        for line in res:
            pts, txt, score = line[0], line[1], line[2]
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            words.append(
                OcrWord(
                    text=str(txt),
                    bbox=[min(xs), min(ys), max(xs), max(ys)],
                    confidence=float(score),
                )
            )
        return words
