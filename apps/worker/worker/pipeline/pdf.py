from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class RenderedPage:
    page_no: int
    image_path: Path
    width: int
    height: int


def render_document(
    input_path: Path,
    output_dir: Path,
    *,
    dpi: int = 300,
    max_pages: int = 20,
) -> list[RenderedPage]:
    """Render a PDF into PNG pages (via PyMuPDF) or copy/convert a single image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = input_path.suffix.lower()

    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        with Image.open(input_path) as img:
            rgb = img.convert("RGB")
            out_path = output_dir / "page-1.png"
            rgb.save(out_path, format="PNG")
            return [
                RenderedPage(
                    page_no=1,
                    image_path=out_path,
                    width=rgb.width,
                    height=rgb.height,
                )
            ]

    if suffix != ".pdf":
        raise ValueError(f"Unsupported input file type: {suffix}")

    import pymupdf

    pm: Any = pymupdf
    doc = pm.open(str(input_path))
    try:
        if doc.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        if len(doc) > max_pages:
            raise ValueError(f"PDF has {len(doc)} pages (max allowed: {max_pages}).")

        zoom = dpi / 72.0
        matrix = pm.Matrix(zoom, zoom)
        pages: list[RenderedPage] = []
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix)
            page_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            out_path = output_dir / f"page-{idx}.png"
            page_img.save(out_path, format="PNG")
            pages.append(
                RenderedPage(
                    page_no=idx,
                    image_path=out_path,
                    width=pix.width,
                    height=pix.height,
                )
            )
        return pages
    finally:
        doc.close()
