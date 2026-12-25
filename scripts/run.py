"""CLI runner: extract invoice fields + overlay image using one of the 4 fine-tuned models.

Usage:
    python scripts/run.py path/to/invoice.pdf --model yolov8x --out ./out
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import cast

from invoice_schema import ModelName, to_docile
from worker.models.registry import create_adapter
from worker.pipeline.overlay import render_overlay
from worker.pipeline.pdf import render_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fine-tuned invoice extraction model.")
    parser.add_argument("input", type=Path, help="Path to invoice PDF or PNG/JPG image.")
    parser.add_argument(
        "--model",
        required=True,
        choices=("gemma4", "qwen3vl", "layoutlmv3", "yolov8x"),
        help="Model adapter to run.",
    )
    parser.add_argument("--out", type=Path, default=Path("out"), help="Output directory.")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("model weight"),
        help="Root directory containing fine-tuned model weights.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out
    pages_dir = out_dir / "pages"
    pages = render_document(args.input, pages_dir, dpi=300)

    model_name = cast(ModelName, args.model)
    adapter = create_adapter(model_name, weights_root=args.weights_dir)
    result = adapter.predict(
        [p.image_path for p in pages],
        document_id=str(uuid.uuid4()),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    unified_path = out_dir / "unified.json"
    docile_path = out_dir / "docile.json"
    unified_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    docile_path.write_text(json.dumps(to_docile(result), indent=2), encoding="utf-8")

    for page in pages:
        render_overlay(
            page.image_path,
            result,
            out_dir / f"overlay-{model_name}-page-{page.page_no}.png",
            page_no=page.page_no,
        )

    print(f"Model: {model_name} ({result.model_version})")
    print(f"Fields extracted: {len(result.fields)} | Line items: {len(result.line_items)}")
    print(f"Warnings: {len(result.warnings)} | Latency: {result.meta.latency_ms} ms")
    print(f"Saved: {unified_path} and {docile_path}")


if __name__ == "__main__":
    main()
