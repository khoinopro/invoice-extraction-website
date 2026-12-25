from __future__ import annotations

from collections import defaultdict
from typing import Any

from invoice_schema.fields import GENERAL_FIELD_SET, LINE_ITEM_FIELDS, clean_label
from invoice_schema.models import (
    ExtractionMeta,
    FieldExtraction,
    LineItemCell,
    LineItemRow,
    ModelName,
    UnifiedExtractionResult,
    bbox_from_pixels,
)


def to_docile(result: UnifiedExtractionResult) -> dict[str, Any]:
    """Convert UnifiedExtractionResult to DocILE ground-truth/evaluation JSON format."""
    field_extractions: list[dict[str, Any]] = []
    for f in result.fields:
        field_extractions.append(
            {
                "text": f.normalized_value if f.normalized_value is not None else f.text,
                "fieldtype": f.label,
                "line_item_id": None,
                "bbox": f.bbox,
                "page": f.page,
                "score": f.confidence,
            }
        )

    line_item_extractions: list[dict[str, Any]] = []
    for row in result.line_items:
        line_item_id = row.row - 1
        for col in LINE_ITEM_FIELDS:
            cell: LineItemCell | None = getattr(row, col)
            if cell is None:
                continue
            line_item_extractions.append(
                {
                    "text": (
                        cell.normalized_value if cell.normalized_value is not None else cell.text
                    ),
                    "fieldtype": col,
                    "line_item_id": line_item_id,
                    "bbox": cell.bbox,
                    "page": row.page,
                    "score": cell.confidence,
                }
            )

    return {
        "field_extractions": field_extractions,
        "line_item_extractions": line_item_extractions,
        "line_item_headers": [],
        "metadata": {
            "document_id": result.document_id,
            "model": result.model,
            "model_version": result.model_version,
            "page_count": result.meta.pages,
        },
    }


def _maybe_normalize_bbox(
    raw_bbox: Any,
    page_width: float | None,
    page_height: float | None,
) -> list[float] | None:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None
    coords = [float(v) for v in raw_bbox]
    if all(0.0 <= v <= 1.0 for v in coords):
        return [round(v, 6) for v in coords]
    if page_width and page_height:
        return bbox_from_pixels(coords, width=page_width, height=page_height)
    return None


def from_docile(
    payload: dict[str, Any],
    *,
    document_id: str,
    model: ModelName,
    model_version: str,
    page_width: float | None = None,
    page_height: float | None = None,
    latency_ms: int | None = None,
) -> UnifiedExtractionResult:
    """Convert DocILE JSON (e.g. Gemma4/Qwen3-VL output) into UnifiedExtractionResult."""
    fields: list[FieldExtraction] = []
    max_page = 1

    for entry in payload.get("field_extractions", []):
        label = clean_label(entry.get("fieldtype"))
        text = entry.get("text")
        if not label or label not in GENERAL_FIELD_SET or not text:
            continue
        page = max(1, int(entry.get("page") or 1))
        max_page = max(max_page, page)
        score = entry.get("score")
        if score is None and entry.get("_ocr_match_score") is not None:
            score = float(entry["_ocr_match_score"])
        fields.append(
            FieldExtraction(
                label=label,
                text=str(text),
                confidence=float(score) if score is not None else None,
                bbox=_maybe_normalize_bbox(entry.get("bbox"), page_width, page_height),
                page=page,
            )
        )

    rows_by_id: dict[int, dict[str, Any]] = defaultdict(lambda: {"page": 1, "cells": {}})
    for entry in payload.get("line_item_extractions", []):
        label = clean_label(entry.get("fieldtype"))
        text = entry.get("text")
        if not label or label not in LINE_ITEM_FIELDS or not text:
            continue
        li_id = int(entry.get("line_item_id") or 0)
        page = max(1, int(entry.get("page") or 1))
        max_page = max(max_page, page)
        score = entry.get("score")
        if score is None and entry.get("_ocr_match_score") is not None:
            score = float(entry["_ocr_match_score"])
        rows_by_id[li_id]["page"] = page
        rows_by_id[li_id]["cells"][label] = LineItemCell(
            text=str(text),
            confidence=float(score) if score is not None else None,
            bbox=_maybe_normalize_bbox(entry.get("bbox"), page_width, page_height),
        )

    line_items: list[LineItemRow] = []
    for idx, li_id in enumerate(sorted(rows_by_id.keys()), start=1):
        row_data = rows_by_id[li_id]
        cells: dict[str, LineItemCell] = row_data["cells"]
        bboxes = [c.bbox for c in cells.values() if c.bbox is not None]
        row_bbox = (
            [
                min(b[0] for b in bboxes),
                min(b[1] for b in bboxes),
                max(b[2] for b in bboxes),
                max(b[3] for b in bboxes),
            ]
            if bboxes
            else None
        )
        line_items.append(
            LineItemRow(
                row=idx,
                page=row_data["page"],
                bbox=row_bbox,
                **cells,
            )
        )

    return UnifiedExtractionResult(
        document_id=document_id,
        model=model,
        model_version=model_version,
        fields=fields,
        line_items=line_items,
        meta=ExtractionMeta(latency_ms=latency_ms, pages=max_page),
    )
