from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from invoice_schema import UnifiedExtractionResult, bbox_from_pixels
from PIL import Image

from worker.models.base import ModelAdapter, StageCallback
from worker.models.chargrid import create_encodings, stack_chargrid_rgb
from worker.pipeline.ocr import OcrEngine, OcrWord, PaddleOcrEngine
from worker.pipeline.postprocess import NormalizedDetection, build_unified_result
from worker.pipeline.tracing import SpanRecorder

YOLO_WIDTH = 1280
YOLO_HEIGHT = 1664
VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor"


def extract_text_inside_box(
    det_box: list[float],
    ocr_words: list[OcrWord],
    *,
    min_overlap_ratio: float = 0.35,
) -> str:
    """Collect OCR words whose area overlaps the detected YOLOv8x box."""
    matched: list[OcrWord] = []
    dx0, dy0, dx1, dy1 = det_box
    for word in ocr_words:
        wx0, wy0, wx1, wy1 = word.bbox
        ix0, iy0 = max(dx0, wx0), max(dy0, wy0)
        ix1, iy1 = min(dx1, wx1), min(dy1, wy1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inter = (ix1 - ix0) * (iy1 - iy0)
        word_area = max(1.0, (wx1 - wx0) * (wy1 - wy0))
        if (inter / word_area) >= min_overlap_ratio:
            matched.append(word)

    matched.sort(key=lambda w: (w.bbox[1], w.bbox[0]))
    return " ".join(w.text.strip() for w in matched if w.text.strip())


class Yolov8xAdapter(ModelAdapter):
    """Fine-tuned 6-channel Chargrid+RGB YOLOv8x adapter (uses PaddleOCR + vendored ultralytics)."""

    name = "yolov8x"
    version = "best.pt"
    ocr_engine = "paddle"

    def __init__(
        self,
        weights_path: Path,
        *,
        conf_threshold: float = 0.25,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self._ocr: OcrEngine = ocr or PaddleOcrEngine()
        self._encs = create_encodings()
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        vendor_str = str(VENDOR_DIR)
        if vendor_str not in sys.path:
            sys.path.insert(0, vendor_str)
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))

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
        detections: list[NormalizedDetection] = []
        total_pages = len(page_paths)

        for page_no, page_path in enumerate(page_paths, start=1):
            with Image.open(page_path) as img:
                resized = img.convert("RGB").resize(
                    (YOLO_WIDTH, YOLO_HEIGHT),
                    Image.Resampling.LANCZOS,
                )
                img_rgb = np.array(resized, dtype=np.uint8)

            if on_stage:
                on_stage(f"page {page_no}/{total_pages} · paddleocr")
            with trace.span(f"model.p{page_no}.paddleocr", page=page_no):
                ocr_words = self._ocr.extract(img_rgb)
            with trace.span(f"model.p{page_no}.chargrid_build", page=page_no):
                stacked = stack_chargrid_rgb(img_rgb, ocr_words, self._encs)
            if on_stage:
                on_stage(f"page {page_no}/{total_pages} · yolo_infer")
            with trace.span(f"model.p{page_no}.yolo_infer", page=page_no):
                results = self._model.predict(
                    stacked,
                    imgsz=(YOLO_HEIGHT, YOLO_WIDTH),
                    conf=self.conf_threshold,
                    verbose=False,
                )

            for box in results[0].boxes:
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls)
                conf = float(box.conf)
                label = str(self._model.names[cls_id])
                text = extract_text_inside_box(xyxy, ocr_words)
                if not text:
                    continue
                detections.append(
                    NormalizedDetection(
                        label=label,
                        text=text,
                        bbox=bbox_from_pixels(xyxy, width=YOLO_WIDTH, height=YOLO_HEIGHT),
                        confidence=conf,
                        page=page_no,
                    )
                )

        with trace.span("model.postprocess"):
            latency_ms = int((time.perf_counter() - t0) * 1000)
            result = build_unified_result(
                detections,
                document_id=document_id,
                model="yolov8x",
                model_version=self.version,
                pages=len(page_paths),
                latency_ms=latency_ms,
                conf_threshold=self.conf_threshold,
            )
        result.meta.timings = list(trace.spans)
        return result
