from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from worker.pipeline.overlay import render_overlay
from worker.pipeline.postprocess import NormalizedDetection, build_unified_result
from worker.pipeline.spatial_merge import RawDetection, merge_spatial_tokens


def test_spatial_merge_horizontal_and_address_vertical() -> None:
    tokens = [
        # Same-line words for sender_name -> should merge horizontally
        RawDetection("B-sender_name", "Corcentric,", [100, 200, 180, 220], 0.90),
        RawDetection("I-sender_name", "LLC", [190, 201, 230, 220], 0.80),
        # Vertically stacked address lines -> should merge
        RawDetection("B-sender_address", "C/O Lockbox 914170", [100, 230, 280, 250], 0.85),
        RawDetection("I-sender_address", "Toronto, ON M5W 0E9", [102, 255, 290, 275], 0.95),
        # Low-confidence noise -> should drop
        RawDetection("B-terms", "noise", [500, 500, 550, 520], 0.20),
    ]
    merged = merge_spatial_tokens(tokens, conf_threshold=0.25)
    by_label = {m.label: m for m in merged}
    assert set(by_label.keys()) == {"sender_name", "sender_address"}
    assert by_label["sender_name"].text == "Corcentric, LLC"
    assert by_label["sender_name"].confidence == pytest.approx(0.85)
    assert by_label["sender_address"].text == "C/O Lockbox 914170 Toronto, ON M5W 0E9"
    assert by_label["sender_address"].confidence == pytest.approx(0.90)


def test_build_unified_result_dedupes_general_and_groups_line_items() -> None:
    detections = [
        # Duplicate amount_total_tax (real 34.55 at 0.95 vs noisy 66.99 at 0.27)
        NormalizedDetection("amount_total_tax", "34.55", [0.85, 0.90, 0.88, 0.91], 0.95),
        NormalizedDetection("amount_total_tax", "66.99", [0.85, 0.45, 0.88, 0.46], 0.27),
        NormalizedDetection("document_id", "CPI007556576", [0.32, 0.06, 0.47, 0.08], 0.98),
        NormalizedDetection("date_issue", "05/31/2025", [0.75, 0.06, 0.83, 0.07], 0.92),
        NormalizedDetection("amount_total_base", "200.00", [0.84, 0.88, 0.88, 0.89], 0.85),
        NormalizedDetection("amount_due", "$234.55", [0.83, 0.96, 0.88, 0.97], 0.93),
        NormalizedDetection("sender_phone", "Phone:800-608-0809", [0.65, 0.25, 0.74, 0.26], 0.99),
        # Line item row 1 (y around 0.41-0.42)
        NormalizedDetection("item_code", "VMRS:045-068-011", [0.09, 0.41, 0.20, 0.43], 0.95),
        NormalizedDetection("item_quantity", "2.00", [0.65, 0.41, 0.68, 0.42], 0.94),
        NormalizedDetection("item_amount", "100.00", [0.72, 0.41, 0.76, 0.42], 0.90),
        NormalizedDetection("item_amount_total", "200.00", [0.85, 0.41, 0.88, 0.42], 0.97),
    ]
    res = build_unified_result(
        detections,
        document_id="doc-1",
        model="yolov8x",
        model_version="best.pt",
        pages=1,
        latency_ms=1200,
    )
    fields = {f.label: f for f in res.fields}
    assert fields["amount_total_tax"].text == "34.55"
    assert fields["vendor_phone"].normalized_value == "800-608-0809"
    assert len(res.line_items) == 1
    assert res.line_items[0].item_code is not None
    assert res.line_items[0].item_code.text == "VMRS:045-068-011"
    assert res.warnings == []


def test_render_overlay_creates_png(tmp_path: Path) -> None:
    src = tmp_path / "page-1.png"
    out = tmp_path / "overlay.png"
    Image.new("RGB", (400, 600), color=(255, 255, 255)).save(src)

    res = build_unified_result(
        [
            NormalizedDetection("document_id", "INV-1", [0.1, 0.1, 0.4, 0.15], 0.95),
            NormalizedDetection("item_code", "SKU-1", [0.1, 0.4, 0.3, 0.45], 0.88),
        ],
        document_id="doc-1",
        model="yolov8x",
        model_version="best.pt",
        pages=1,
    )
    rendered = render_overlay(src, res, out, page_no=1)
    assert rendered.exists()
    with Image.open(rendered) as img:
        assert img.size == (400, 600)
