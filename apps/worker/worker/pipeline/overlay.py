from __future__ import annotations

from pathlib import Path

from invoice_schema import LINE_ITEM_FIELDS, UnifiedExtractionResult, bbox_to_pixels
from PIL import Image, ImageDraw, ImageFont

GENERAL_COLOR = (0, 160, 60)  # green for general fields
ITEM_COLOR = (30, 100, 220)  # blue for line-item cells


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_labeled_box(
    draw: ImageDraw.ImageDraw,
    bbox_px: list[float],
    label: str,
    color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_width: int,
) -> None:
    x0, y0, x1, y1 = bbox_px
    draw.rectangle([x0, y0, x1, y1], outline=color, width=stroke_width)

    text_bbox = draw.textbbox((0, 0), label, font=font)
    tw = text_bbox[2] - text_bbox[0]
    th = text_bbox[3] - text_bbox[1]
    pad = max(3, stroke_width)
    ty0 = max(0.0, y0 - th - pad * 2)
    draw.rectangle([x0, ty0, x0 + tw + pad * 2, ty0 + th + pad * 2], fill=color)
    draw.text((x0 + pad, ty0 + pad), label, fill=(255, 255, 255), font=font)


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

        font_size = max(18, int(height * 0.015))
        stroke = max(3, int(width * 0.0022))
        font = _load_font(font_size)

        for f in result.fields:
            if f.page != page_no or f.bbox is None:
                continue
            conf_str = f": {f.confidence:.2f}" if f.confidence is not None else ""
            _draw_labeled_box(
                draw,
                bbox_to_pixels(f.bbox, width, height),
                f"{f.label}{conf_str}",
                GENERAL_COLOR,
                font,
                stroke,
            )

        for row in result.line_items:
            if row.page != page_no:
                continue
            for col in LINE_ITEM_FIELDS:
                cell = getattr(row, col)
                if cell is None or cell.bbox is None:
                    continue
                conf_str = f": {cell.confidence:.2f}" if cell.confidence is not None else ""
                _draw_labeled_box(
                    draw,
                    bbox_to_pixels(cell.bbox, width, height),
                    f"{col}#{row.row}{conf_str}",
                    ITEM_COLOR,
                    font,
                    stroke,
                )

        img.save(output_path, format="PNG")
    return output_path
