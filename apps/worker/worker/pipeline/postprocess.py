from __future__ import annotations

from dataclasses import dataclass

from invoice_schema import (
    ExtractionMeta,
    FieldExtraction,
    LineItemCell,
    LineItemRow,
    ModelName,
    UnifiedExtractionResult,
    clean_label,
    normalize_result,
    validate_extraction,
)
from invoice_schema.fields import GENERAL_FIELD_SET, LINE_ITEM_FIELD_SET


@dataclass(frozen=True)
class NormalizedDetection:
    """Single detection already converted to canonical 0-1 bbox coordinates."""

    label: str
    text: str
    bbox: list[float] | None
    confidence: float | None
    page: int = 1


def _y_overlap_ratio(box_a: list[float], box_b: list[float]) -> float:
    inter = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    min_h = min(box_a[3] - box_a[1], box_b[3] - box_b[1])
    if min_h <= 0:
        return 0.0
    return inter / min_h


def group_line_items_by_y(
    item_detections: list[NormalizedDetection],
    *,
    y_overlap_threshold: float = 0.35,
    y_center_tolerance: float = 0.015,
) -> list[LineItemRow]:
    """Group flat line-item detections (from YOLO/LayoutLMv3) into table rows by y-position."""
    by_page: dict[int, list[NormalizedDetection]] = {}
    for det in item_detections:
        if det.bbox is None:
            continue
        by_page.setdefault(det.page, []).append(det)

    rows: list[LineItemRow] = []
    row_counter = 1

    for page in sorted(by_page.keys()):
        dets = sorted(
            by_page[page],
            key=lambda d: ((d.bbox[1] + d.bbox[3]) / 2.0 if d.bbox else 0.0),
        )
        clusters: list[list[NormalizedDetection]] = []
        for det in dets:
            assert det.bbox is not None
            det_yc = (det.bbox[1] + det.bbox[3]) / 2.0
            placed = False
            for cluster in clusters:
                # Compare against cluster's vertical span
                c_y0 = min(d.bbox[1] for d in cluster if d.bbox)
                c_y1 = max(d.bbox[3] for d in cluster if d.bbox)
                c_yc = (c_y0 + c_y1) / 2.0
                if (
                    _y_overlap_ratio(det.bbox, [0.0, c_y0, 1.0, c_y1]) >= y_overlap_threshold
                    or abs(det_yc - c_yc) <= y_center_tolerance
                ):
                    cluster.append(det)
                    placed = True
                    break
            if not placed:
                clusters.append([det])

        for cluster in clusters:
            # For each line-item column in this row, pick highest-confidence detection
            cells: dict[str, LineItemCell] = {}
            best_conf: dict[str, float] = {}
            for det in cluster:
                conf = det.confidence if det.confidence is not None else 0.0
                if det.label not in cells or conf > best_conf[det.label]:
                    cells[det.label] = LineItemCell(
                        text=det.text,
                        confidence=det.confidence,
                        bbox=det.bbox,
                    )
                    best_conf[det.label] = conf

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
            rows.append(LineItemRow(row=row_counter, page=page, bbox=row_bbox, **cells))
            row_counter += 1

    return rows


def build_unified_result(
    detections: list[NormalizedDetection],
    *,
    document_id: str,
    model: ModelName,
    model_version: str,
    pages: int,
    latency_ms: int | None = None,
    conf_threshold: float = 0.25,
) -> UnifiedExtractionResult:
    """Deduplicate general fields, group line items, normalize values, and run FR-4.5 validation."""
    best_general: dict[str, NormalizedDetection] = {}
    line_item_dets: list[NormalizedDetection] = []

    for det in detections:
        if det.confidence is not None and det.confidence < conf_threshold:
            continue
        canonical = clean_label(det.label)
        if canonical is None or not det.text.strip():
            continue
        cleaned = NormalizedDetection(
            label=canonical,
            text=det.text.strip(),
            bbox=det.bbox,
            confidence=det.confidence,
            page=det.page,
        )
        if canonical in GENERAL_FIELD_SET:
            prev = best_general.get(canonical)
            prev_conf = prev.confidence if (prev and prev.confidence is not None) else -1.0
            curr_conf = cleaned.confidence if cleaned.confidence is not None else 0.0
            if prev is None or curr_conf > prev_conf:
                best_general[canonical] = cleaned
        elif canonical in LINE_ITEM_FIELD_SET:
            line_item_dets.append(cleaned)

    fields = [
        FieldExtraction(
            label=det.label,
            text=det.text,
            confidence=det.confidence,
            bbox=det.bbox,
            page=det.page,
        )
        for det in best_general.values()
    ]
    line_items = group_line_items_by_y(line_item_dets)

    raw_result = UnifiedExtractionResult(
        document_id=document_id,
        model=model,
        model_version=model_version,
        fields=fields,
        line_items=line_items,
        meta=ExtractionMeta(latency_ms=latency_ms, pages=max(1, pages)),
    )
    normalized = normalize_result(raw_result)
    normalized.warnings = validate_extraction(normalized)
    return normalized
