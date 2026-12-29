from __future__ import annotations

from pathlib import Path

import pytest
from invoice_schema import from_docile

from worker.models.registry import create_adapter
from worker.models.vlm_common import (
    merge_four_pass_docile,
    refine_docile_bboxes_with_ocr,
    try_parse_json,
)
from worker.pipeline.ocr import OcrWord


def test_try_parse_json_handles_fences_and_truncation() -> None:
    fenced = '```json\n{"fields": {"document_id": {"text": "INV-1"}}}\n```'
    assert try_parse_json(fenced)["fields"]["document_id"]["text"] == "INV-1"

    truncated = '{"fields": {"document_id": {"text": "INV-2"}}'
    assert try_parse_json(truncated)["fields"]["document_id"]["text"] == "INV-2"

    mid_string = (
        '{"fields": {"document_id": {"text": "CPI007529709", "bbox": [1,2,3,4]}, '
        '"sender_address": {"text": "C/O Lockbox 9141'
    )
    assert try_parse_json(mid_string)["fields"]["document_id"]["text"] == "CPI007529709"


def test_four_pass_merge_and_rapidocr_bbox_refinement() -> None:
    identity = {
        "fields": {
            "document_id": {"text": "CPI007556576", "bbox": [10, 10, 20, 20], "page": 1},
            "date_issue": {"text": "05/31/2025", "bbox": [10, 30, 20, 40], "page": 1},
        }
    }
    amounts = {
        "fields": {
            "amount_due": {"text": "$301.30", "bbox": [10, 90, 20, 100], "page": 1},
        }
    }
    tax = {
        "tax_rows": [
            {"tax_name": {"text": "HST Tax", "bbox": [10, 80, 20, 85], "page": 1}},
        ]
    }
    lines = {
        "line_items": [
            {
                "line_item_id": 0,
                "page": 1,
                "fields": {
                    "item_code": {"text": "VMRS:045-068-011", "bbox": [5, 50, 15, 60]},
                    "item_amount_total": {"text": "73.55", "bbox": [80, 50, 90, 60]},
                },
            }
        ]
    }

    merged = merge_four_pass_docile(identity, amounts, tax, lines, page_no=1)
    assert len(merged["field_extractions"]) == 4
    assert len(merged["line_item_extractions"]) == 2

    ocr_words = [
        OcrWord("CPI007556576", [414.0, 111.6, 606.7, 134.9], 0.99),
        OcrWord("VMRS:045-068-011", [113.1, 685.0, 264.0, 724.0], 0.98),
    ]
    refined = refine_docile_bboxes_with_ocr(merged, ocr_words)
    doc_entry = next(
        e for e in refined["field_extractions"] if e["fieldtype"] == "document_id"
    )
    assert doc_entry["bbox"] == [414.0, 111.6, 606.7, 134.9]
    assert doc_entry["_ocr_match_score"] == pytest.approx(1.0)

    unified = from_docile(
        refined,
        document_id="doc-vlm",
        model="gemma4",
        model_version="final_adapter_v1",
        page_width=1275,
        page_height=1650,
    )
    doc_field = next(f for f in unified.fields if f.label == "document_id")
    assert doc_field.confidence == pytest.approx(1.0)


def test_registry_creates_all_four_adapters() -> None:
    root = Path("model weight")
    for name, expected_ocr in (
        ("yolov8x", "paddle"),
        ("layoutlmv3", "paddle"),
        ("gemma4", "rapid"),
        ("qwen3vl", "rapid"),
    ):
        adapter = create_adapter(name, weights_root=root)  # type: ignore[arg-type]
        assert adapter.name == name
        assert adapter.ocr_engine == expected_ocr
