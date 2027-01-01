from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from invoice_schema.fields import GENERAL_FIELD_SET

ModelName = Literal["gemma4", "qwen3vl", "layoutlmv3", "yolov8x"]
Severity = Literal["warning", "error"]


def _validate_normalized_bbox(bbox: list[float] | None) -> list[float] | None:
    if bbox is None:
        return None
    if len(bbox) != 4:
        raise ValueError("bbox must have exactly 4 coordinates [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (float(v) for v in bbox)
    for v in (x0, y0, x1, y1):
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"normalized bbox coordinate {v} out of range [0.0, 1.0]")
    if x0 > x1 or y0 > y1:
        raise ValueError(f"invalid bbox ordering: {[x0, y0, x1, y1]}")
    return [round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def bbox_from_pixels(bbox: list[float], width: float, height: float) -> list[float]:
    """Convert pixel [x0, y0, x1, y1] into canonical 0-1 normalized coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    x0, y0, x1, y1 = (float(v) for v in bbox)
    nx0, nx1 = sorted((_clamp01(x0 / width), _clamp01(x1 / width)))
    ny0, ny1 = sorted((_clamp01(y0 / height), _clamp01(y1 / height)))
    return [round(nx0, 6), round(ny0, 6), round(nx1, 6), round(ny1, 6)]


def bbox_from_1000(bbox: list[float]) -> list[float]:
    """Convert LayoutLMv3 0-1000 box_2d into canonical 0-1 normalized coordinates."""
    return bbox_from_pixels(bbox, width=1000.0, height=1000.0)


def bbox_to_pixels(bbox: list[float], width: float, height: float) -> list[float]:
    """Convert canonical 0-1 bbox back to pixel [x0, y0, x1, y1]."""
    x0, y0, x1, y1 = bbox
    return [x0 * width, y0 * height, x1 * width, y1 * height]


def bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x0, y0, x1, y1] boxes in the same coordinate space."""
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class FieldExtraction(BaseModel):
    label: str
    text: str
    normalized_value: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    bbox: list[float] | None = None
    page: int = Field(default=1, ge=1)

    @field_validator("label")
    @classmethod
    def validate_general_label(cls, value: str) -> str:
        if value not in GENERAL_FIELD_SET:
            raise ValueError(f"'{value}' is not one of the 18 canonical general fields")
        return value

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        return _validate_normalized_bbox(value)


class LineItemCell(BaseModel):
    text: str
    normalized_value: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    bbox: list[float] | None = None

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        return _validate_normalized_bbox(value)


class LineItemRow(BaseModel):
    row: int = Field(ge=1)
    page: int = Field(default=1, ge=1)
    item_code: LineItemCell | None = None
    item_description: LineItemCell | None = None
    item_quantity: LineItemCell | None = None
    item_uom: LineItemCell | None = None
    item_amount: LineItemCell | None = None
    item_amount_total: LineItemCell | None = None
    bbox: list[float] | None = None

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        return _validate_normalized_bbox(value)


class ValidationWarning(BaseModel):
    rule: str
    severity: Severity = "warning"
    field: str
    message: str


class TraceSpan(BaseModel):
    step: str
    duration_ms: int = Field(ge=0)
    detail: dict[str, Any] = Field(default_factory=dict)


class ExtractionMeta(BaseModel):
    latency_ms: int | None = Field(default=None, ge=0)
    pages: int = Field(default=1, ge=1)
    cold_start: bool | None = None
    timings: list[TraceSpan] = Field(default_factory=list)


class UnifiedExtractionResult(BaseModel):
    document_id: str
    model: ModelName
    model_version: str
    fields: list[FieldExtraction] = Field(default_factory=list)
    line_items: list[LineItemRow] = Field(default_factory=list)
    warnings: list[ValidationWarning] = Field(default_factory=list)
    meta: ExtractionMeta = Field(default_factory=ExtractionMeta)
