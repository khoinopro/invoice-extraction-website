from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

from invoice_schema.models import LineItemCell, UnifiedExtractionResult

ISO_DATE_VENDORS: tuple[str, ...] = (
    "ASB TRUCK",
    "AUTO BODY GLASS",
    "AZ TOWING",
    "AUTOTRIM",
)

_DATE_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y",
    "%m/%d/%y",
    "%Y-%m-%d",
    "%d-%b-%y",
    "%d-%b-%Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%Y/%m/%d",
)

_AMOUNT_LABELS: frozenset[str] = frozenset(
    {
        "tax_amount",
        "amount_due",
        "amount_total_tax",
        "amount_total_base",
    }
)

_DATE_LABELS: frozenset[str] = frozenset({"date_issue", "date_due"})


def _is_exception_vendor(vendor: str | None) -> bool:
    if not vendor:
        return False
    upper = vendor.upper()
    return any(name in upper for name in ISO_DATE_VENDORS)


def normalize_amount(text: str) -> str:
    """Strip currency/percent symbols while preserving commas and trailing decimals."""
    cleaned = text.strip()
    cleaned = re.sub(r"^\s*(?:CAD|USD|EUR|GBP)?\s*[$€£]\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip("%").strip()
    return cleaned


def parse_decimal(text: str | None) -> Decimal | None:
    """Parse a formatted amount string into Decimal for arithmetic validation."""
    if not text:
        return None
    cleaned = normalize_amount(text).replace(",", "")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def parse_date_obj(text: str | None) -> datetime | None:
    if not text:
        return None
    # Strip trailing time-of-day (e.g. "05/31/2025 14:30:00" or "2025-04-04T00:00:00")
    raw = re.split(r"[T\s]+\d{1,2}:\d{2}", text.strip(), maxsplit=1)[0].strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def normalize_date(text: str, vendor: str | None = None) -> str:
    """Normalize dates to m/d/yyyy (no leading zeros), or YYYY-MM-DD for exception vendors."""
    dt = parse_date_obj(text)
    if dt is None:
        return text.strip()
    if _is_exception_vendor(vendor):
        return dt.strftime("%Y-%m-%d")
    return f"{dt.month}/{dt.day}/{dt.year}"


def normalize_text(text: str, *, preserve_newlines: bool = False) -> str:
    cleaned = text.strip()
    if not preserve_newlines:
        cleaned = re.sub(r"\s*\r?\n\s*", " ", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.rstrip(".,;:")


def normalize_phone(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:phone|tel|ph)\s*[:.]?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*(?:ext\.?|x)\s*\d+\s*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def normalize_po_id(text: str) -> str:
    cleaned = text.strip()
    # Generic zero-padded sequence like mc000061079 -> keep last 5 digits
    if re.fullmatch(r"[A-Za-z]{1,3}0{2,}\d{5}", cleaned):
        return cleaned[-5:]
    return cleaned


def normalize_for_eval(text: str | None) -> str:
    """Alphanumeric-only lowercase normalization matching evaluate/*.py."""
    if not text:
        return ""
    return re.sub(r"[^a-zA-Z0-9]", "", str(text)).lower()


def _detect_vendor(result: UnifiedExtractionResult) -> str | None:
    for field in result.fields:
        if field.label == "sender_name" and field.text.strip():
            return field.text.strip()
    return None


def _normalize_cell(cell: LineItemCell | None, kind: str, preserve_newlines: bool) -> None:
    if cell is None:
        return
    if kind in ("item_quantity", "item_amount", "item_amount_total"):
        cell.normalized_value = normalize_amount(cell.text)
    else:
        cell.normalized_value = normalize_text(cell.text, preserve_newlines=preserve_newlines)


def normalize_result(
    result: UnifiedExtractionResult,
    vendor: str | None = None,
) -> UnifiedExtractionResult:
    """Populate normalized_value on every general field and line-item cell (returns a copy)."""
    out = result.model_copy(deep=True)
    effective_vendor = vendor or _detect_vendor(out)
    preserve_newlines = _is_exception_vendor(effective_vendor)

    for field in out.fields:
        if field.label in _AMOUNT_LABELS:
            field.normalized_value = normalize_amount(field.text)
        elif field.label in _DATE_LABELS:
            field.normalized_value = normalize_date(field.text, vendor=effective_vendor)
        elif field.label == "vendor_phone":
            field.normalized_value = normalize_phone(field.text)
        elif field.label == "purchase_order_id":
            field.normalized_value = normalize_po_id(field.text)
        else:
            field.normalized_value = normalize_text(
                field.text,
                preserve_newlines=preserve_newlines,
            )

    for row in out.line_items:
        _normalize_cell(row.item_code, "item_code", False)
        _normalize_cell(row.item_description, "item_description", preserve_newlines)
        _normalize_cell(row.item_quantity, "item_quantity", False)
        _normalize_cell(row.item_uom, "item_uom", False)
        _normalize_cell(row.item_amount, "item_amount", False)
        _normalize_cell(row.item_amount_total, "item_amount_total", False)

    return out
