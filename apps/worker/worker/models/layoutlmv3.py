from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from invoice_schema import UnifiedExtractionResult, bbox_from_1000
from PIL import Image

from worker.models.base import ModelAdapter, StageCallback
from worker.pipeline.ocr import OcrEngine, OcrWord, PaddleOcrEngine
from worker.pipeline.postprocess import NormalizedDetection, build_unified_result
from worker.pipeline.spatial_merge import RawDetection, merge_spatial_tokens
from worker.pipeline.tracing import SpanRecorder

BASE_MODEL_NAME = "microsoft/layoutlmv3-base"


def load_label_config(config_path: Path) -> dict[int, str]:
    """Load id2label mapping from label_config.json (49 BIO classes)."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    return {int(v): str(k) for k, v in cfg["label2id"].items()}


def ocr_words_to_layoutlm_boxes(
    ocr_words: list[OcrWord],
    width: int,
    height: int,
) -> tuple[list[str], list[list[int]]]:
    """Convert pixel OCR words to LayoutLMv3 0-1000 integer boxes."""
    tokens: list[str] = []
    boxes: list[list[int]] = []
    for word in ocr_words:
        txt = word.text.strip()
        if not txt:
            continue
        x0 = max(0, min(1000, int(word.bbox[0] * 1000.0 / width)))
        y0 = max(0, min(1000, int(word.bbox[1] * 1000.0 / height)))
        x1 = max(0, min(1000, int(word.bbox[2] * 1000.0 / width)))
        y1 = max(0, min(1000, int(word.bbox[3] * 1000.0 / height)))
        tokens.append(txt)
        boxes.append([x0, y0, max(x0, x1), max(y0, y1)])
    return tokens, boxes


class LayoutLMv3Adapter(ModelAdapter):
    """Fine-tuned LayoutLMv3 adapter (custom ModelModule + sliding window 512/128 + PaddleOCR)."""

    name = "layoutlmv3"
    version = "v1"
    ocr_engine = "paddle"

    def __init__(
        self,
        weights_path: Path,
        label_config_path: Path,
        *,
        conf_threshold: float = 0.25,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.label_config_path = label_config_path
        self.conf_threshold = conf_threshold
        self._ocr: OcrEngine = ocr or PaddleOcrEngine()
        self._id2label: dict[int, str] = {}
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None

    def load(self) -> None:
        if self._model is not None:
            return

        import torch
        import torch.nn as nn
        from transformers import (
            LayoutLMv3ForTokenClassification,
            LayoutLMv3ImageProcessor,
            LayoutLMv3Processor,
            LayoutLMv3TokenizerFast,
        )

        self._id2label = load_label_config(self.label_config_path)
        num_labels = len(self._id2label)

        class ModelModule(nn.Module):  # type: ignore[misc]
            def __init__(self, n_classes: int) -> None:
                super().__init__()
                self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                    BASE_MODEL_NAME,
                    num_labels=n_classes,
                    ignore_mismatched_sizes=True,
                )
                self.register_buffer("class_weights", torch.ones(n_classes, dtype=torch.float32))

            def forward(
                self,
                input_ids: Any,
                attention_mask: Any,
                bbox: Any,
                pixel_values: Any,
            ) -> Any:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    bbox=bbox,
                    pixel_values=pixel_values,
                )
                return out.logits, None

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        feature_extractor = LayoutLMv3ImageProcessor(apply_ocr=False)
        tokenizer = LayoutLMv3TokenizerFast.from_pretrained(BASE_MODEL_NAME)
        self._processor = LayoutLMv3Processor(  # type: ignore[no-untyped-call]
            tokenizer=tokenizer,
            image_processor=feature_extractor,
        )

        model = ModelModule(num_labels)
        state = torch.load(str(self.weights_path), map_location="cpu")
        model.load_state_dict(state, strict=False)
        model.to(self._device)
        model.eval()
        self._model = model

    def predict(
        self,
        page_paths: list[Path],
        *,
        document_id: str,
        on_stage: StageCallback | None = None,
    ) -> UnifiedExtractionResult:
        self.load()
        import torch
        import torch.nn.functional as nnf

        trace = SpanRecorder()
        t0 = time.perf_counter()
        raw_detections: list[RawDetection] = []
        total_pages = len(page_paths)

        for page_no, page_path in enumerate(page_paths, start=1):
            with Image.open(page_path) as img:
                pil_rgb = img.convert("RGB")
                img_np = np.array(pil_rgb, dtype=np.uint8)

            if on_stage:
                on_stage(f"page {page_no}/{total_pages} · paddleocr")
            with trace.span(f"model.p{page_no}.paddleocr", page=page_no):
                ocr_words = self._ocr.extract(img_np)
                tokens, boxes = ocr_words_to_layoutlm_boxes(
                    ocr_words, pil_rgb.width, pil_rgb.height
                )
            if not tokens:
                continue

            if on_stage:
                on_stage(f"page {page_no}/{total_pages} · layoutlmv3_infer")
            with trace.span(f"model.p{page_no}.layoutlmv3_infer", page=page_no):
                encoding = self._processor(
                    pil_rgb,
                    tokens,
                    boxes=boxes,
                    max_length=512,
                    stride=128,
                    padding="max_length",
                    truncation=True,
                    return_overflowing_tokens=True,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )

                best_per_word: dict[int, dict[str, Any]] = {}
                for chunk_idx in range(len(encoding.input_ids)):
                    with torch.no_grad():
                        inputs = {
                            k: encoding[k][chunk_idx].unsqueeze(0).to(self._device)
                            for k in ("input_ids", "attention_mask", "bbox", "pixel_values")
                        }
                        logits, _ = self._model(**inputs)
                        probs = nnf.softmax(logits.squeeze(0), dim=-1).cpu().numpy()
                        pred_ids = logits.argmax(dim=-1).squeeze(0).cpu().tolist()

                    offsets = encoding["offset_mapping"][chunk_idx]
                    chunk_boxes = encoding["bbox"][chunk_idx]
                    for tok_idx, word_id in enumerate(encoding.word_ids(chunk_idx)):
                        if word_id is None or int(offsets[tok_idx][0]) != 0:
                            continue
                        label_id = int(pred_ids[tok_idx])
                        prob = float(probs[tok_idx][label_id])
                        if word_id not in best_per_word or prob > best_per_word[word_id]["prob"]:
                            best_per_word[word_id] = {
                                "label": self._id2label.get(label_id, "O"),
                                "prob": prob,
                                "box": [float(v) for v in chunk_boxes[tok_idx].tolist()],
                                "text": tokens[word_id],
                            }

                for word_id in sorted(best_per_word.keys()):
                    item = best_per_word[word_id]
                    if item["label"] == "O" or item["prob"] <= self.conf_threshold:
                        continue
                    raw_detections.append(
                        RawDetection(
                            label=item["label"],
                            text=item["text"],
                            bbox=item["box"],
                            confidence=item["prob"],
                            page=page_no,
                        )
                    )

        with trace.span("model.spatial_merge"):
            merged = merge_spatial_tokens(raw_detections, conf_threshold=self.conf_threshold)
            normalized_dets = [
                NormalizedDetection(
                    label=m.label,
                    text=m.text,
                    bbox=bbox_from_1000(m.bbox),
                    confidence=m.confidence,
                    page=m.page,
                )
                for m in merged
            ]

        with trace.span("model.postprocess"):
            latency_ms = int((time.perf_counter() - t0) * 1000)
            result = build_unified_result(
                normalized_dets,
                document_id=document_id,
                model="layoutlmv3",
                model_version=self.version,
                pages=len(page_paths),
                latency_ms=latency_ms,
                conf_threshold=self.conf_threshold,
            )
        result.meta.timings = list(trace.spans)
        return result
