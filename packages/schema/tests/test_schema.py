from __future__ import annotations

import pytest

from invoice_schema import (
    GENERAL_FIELDS,
    LINE_ITEM_FIELDS,
    FieldExtraction,
    LineItemCell,
    LineItemRow,
    UnifiedExtractionResult,
    bbox_from_1000,
    bbox_from_pixels,
    bbox_iou,
    bbox_to_pixels,
    clean_label,
    from_docile,
    normalize_amount,
    normalize_date,
    normalize_for_eval,
    normalize_phone,
    normalize_po_id,
    normalize_result,
    to_docile,
    validate_extraction,
)


def test_canonical_field_counts_and_aliases() -> None:
    assert len(GENERAL_FIELDS) == 18
    assert len(LINE_ITEM_FIELDS) == 6
    assert clean_label("B-date_issue") == "date_issue"
    assert clean_label("I-recipient_address") == "recipient_address"
    assert clean_label("sender_phone") == "vendor_phone"
    assert clean_label("B-vendor_vat_id") == "sender_vat_id"
    assert clean_label("currency") is None
    assert clean_label("O") is None


def test_bbox_conversions_and_iou() -> None:
    norm = bbox_from_pixels([128, 166.4, 640, 832], width=1280, height=1664)
    assert norm == [0.1, 0.1, 0.5, 0.5]
    assert bbox_to_pixels(norm, 1280, 1664) == pytest.approx([128, 166.4, 640, 832])
    assert bbox_from_1000([752, 75, 831, 89]) == [0.752, 0.075, 0.831, 0.089]
    assert bbox_iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]) == pytest.approx(1.0)
    assert bbox_iou([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.8, 0.8]) == 0.0


def test_normalizer_rules() -> None:
    assert normalize_amount("$1,159.20") == "1,159.20"
    assert normalize_amount("145.00000") == "145.00000"
    assert normalize_date("04-feb-25") == "2/4/2025"
    assert normalize_date("05/31/2025 10:15:00") == "5/31/2025"
    assert normalize_date("05/31/2025", vendor="ASB TRUCK AND TRAILER REPAIR") == "2025-05-31"
    assert normalize_phone("Phone:800-608-0809 ext. 12") == "800-608-0809"
    assert normalize_po_id("mc000061079") == "61079"
    assert normalize_po_id("51-189709") == "51-189709"
    assert normalize_for_eval("$301.30!") == "30130"


def test_validation_passes_on_consistent_invoice() -> None:
    result = UnifiedExtractionResult(
        document_id="doc-1",
        model="yolov8x",
        model_version="best.pt",
        fields=[
            FieldExtraction(label="document_id", text="CPI007556576", confidence=0.98),
            FieldExtraction(label="date_issue", text="05/31/2025", confidence=0.92),
            FieldExtraction(label="date_due", text="07/02/2025", confidence=0.95),
            FieldExtraction(label="amount_total_base", text="200.00", confidence=0.90),
            FieldExtraction(label="amount_total_tax", text="26.00", confidence=0.91),
            FieldExtraction(label="amount_due", text="$226.00", confidence=0.93),
        ],
        line_items=[
            LineItemRow(
                row=1,
                item_quantity=LineItemCell(text="2.00"),
                item_amount=LineItemCell(text="100.00"),
                item_amount_total=LineItemCell(text="200.00"),
            )
        ],
    )
    normalized = normalize_result(result)
    assert normalized.fields[1].normalized_value == "5/31/2025"
    assert normalized.fields[5].normalized_value == "226.00"
    assert validate_extraction(normalized) == []


def test_validation_catches_math_date_and_confidence_issues() -> None:
    result = UnifiedExtractionResult(
        document_id="doc-2",
        model="layoutlmv3",
        model_version="v1",
        fields=[
            FieldExtraction(label="document_id", text="INV-2", confidence=0.40),
            FieldExtraction(label="date_issue", text="06/10/2025", confidence=0.90),
            FieldExtraction(label="date_due", text="06/01/2025", confidence=0.90),
            FieldExtraction(label="amount_total_base", text="265.75", confidence=0.90),
            FieldExtraction(label="amount_total_tax", text="34.55", confidence=0.90),
            FieldExtraction(label="amount_due", text="$301.30", confidence=0.90),
        ],
        line_items=[
            LineItemRow(
                row=1,
                item_quantity=LineItemCell(text="2.00"),
                item_amount=LineItemCell(text="50.00"),
                item_amount_total=LineItemCell(text="120.00"),
            )
        ],
    )
    rules = {w.rule for w in validate_extraction(result)}
    assert "low_confidence" in rules
    assert "date_order_invalid" in rules
    assert "total_mismatch" in rules
    assert "line_item_math_mismatch" in rules
    assert "line_items_sum_mismatch" in rules


def test_docile_round_trip_conversion() -> None:
    docile_in = {
        "field_extractions": [
            {
                "fieldtype": "document_id",
                "text": "CPI007556576",
                "bbox": [414.0, 111.6, 606.7, 134.9],
                "page": 1,
                "score": None,
                "_ocr_match_score": 0.94,
            },
            {
                "fieldtype": "sender_phone",
                "text": "Phone:800-608-0809",
                "bbox": None,
                "page": 1,
            },
            {
                "fieldtype": "currency",
                "text": "cad",
                "bbox": None,
                "page": 1,
            },
        ],
        "line_item_extractions": [
            {
                "fieldtype": "item_code",
                "text": "VMRS:045-068-011",
                "line_item_id": 0,
                "bbox": [113.1, 685.0, 264.0, 724.0],
                "page": 1,
            }
        ],
    }
    unified = from_docile(
        docile_in,
        document_id="uuid-1",
        model="gemma4",
        model_version="final_adapter_v1",
        page_width=1275,
        page_height=1650,
    )
    assert len(unified.fields) == 2  # currency ignored, sender_phone -> vendor_phone
    assert unified.fields[0].confidence == pytest.approx(0.94)
    assert unified.fields[1].label == "vendor_phone"
    assert len(unified.line_items) == 1
    assert unified.line_items[0].row == 1

    docile_out = to_docile(unified)
    assert len(docile_out["field_extractions"]) == 2
    assert docile_out["line_item_extractions"][0]["line_item_id"] == 0
