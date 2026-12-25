from __future__ import annotations

from pathlib import Path

from invoice_schema import LINE_ITEM_FIELDS, UnifiedExtractionResult, bbox_to_pixels
from PIL import Image, ImageDraw

GENERAL_COLOR = (0, 180, 70)  # green for general fields
ITEM_COLOR = (30, 120, 230)  # blue for line-item cells


def render_overlay(
    page_image_path: Path,
    result: UnifiedExtractionResult,
    output_path: Path,
    *,
    page_no: int = 1,
) -> Path:
    """Draw labeled bounding boxes + confidence scores onto a page image (desired_output style)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(page_image_path) as base_img:
        img = base_img.convert("RGB")
        draw = ImageDraw.Draw(img)
        width, height = img.size

        for f in result.fields:
            if f.page != page_no or f.bbox is None:
                continue
            x0, y0, x1, y1 = bbox_to_pixels(f.bbox, width, height)
            draw.rectangle([x0, y0, x1, y1], outline=GENERAL_COLOR, width=2)
            conf_str = f": {f.confidence:.2f}" if f.confidence is not None else ""
            draw.text((x0, max(0.0, y0 - 14.0)), f"{f.label}{conf_str}", fill=GENERAL_COLOR)

        for row in result.line_items:
            if row.page != page_no:
                continue
            for col in LINE_ITEM_FIELDS:
                cell = getattr(row, col)
                if cell is None or cell.bbox is None:
                    continue
                x0, y0, x1, y1 = bbox_to_pixels(cell.bbox, width, height)
                draw.rectangle([x0, y0, x1, y1], outline=ITEM_COLOR, width=2)
                conf_str = f": {cell.confidence:.2f}" if cell.confidence is not None else ""
                draw.text(
                    (x0, max(0.0, y0 - 14.0)),
                    f"{col}#{row.row}{conf_str}",
                    fill=ITEM_COLOR,
                )

        img.save(output_path, format="PNG")
    return output_path
