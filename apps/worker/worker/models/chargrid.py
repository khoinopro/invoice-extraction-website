from __future__ import annotations

from typing import Any

import numpy as np

from worker.pipeline.ocr import OcrWord

# Exact 107-character alphabet from demo_notebook/Yolov8x.ipynb
CHARGRID_CHARACTERS: tuple[str, ...] = (
    "!", '"', "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">",
    "?", "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "]",
    "_", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
    "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "|", "£", "°",
    "À", "Ç", "È", "É", "Ô", "à", "â", "ç", "è", "é", "ê", "ô", "û", "€",
)


def create_encodings(
    chars: tuple[str, ...] = CHARGRID_CHARACTERS,
) -> dict[str, np.ndarray[Any, Any]]:
    """Map each character to a 3-channel float vector in [0, 1] using base-N 3-digit encoding."""
    full_chars = ["", *chars]
    base = int(np.ceil(np.cbrt(len(full_chars))))
    encs: dict[str, np.ndarray[Any, Any]] = {}
    for idx, ch in enumerate(full_chars):
        rep = np.base_repr(idx, base=base).zfill(3)
        encs[ch] = np.array([int(v) for v in rep], dtype=np.float32) / float(base - 1)
    return encs


def build_chargrid(
    ocr_words: list[OcrWord],
    height: int,
    width: int,
    encs: dict[str, np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """Build the 3-channel uint8 Chargrid map [H, W, 3] from OCR boxes and text."""
    grid = np.zeros((height, width, 3), dtype=np.float32)
    for word in ocr_words:
        if not word.text:
            continue
        x0 = max(0, min(width, int(word.bbox[0])))
        y0 = max(0, min(height, int(word.bbox[1])))
        x1 = max(0, min(width, int(word.bbox[2])))
        y1 = max(0, min(height, int(word.bbox[3])))
        if x1 <= x0 or y1 <= y0:
            continue
        char_w = (x1 - x0) / len(word.text)
        for i, ch in enumerate(word.text):
            vec = encs.get(ch)
            if vec is None:
                continue
            cx0 = max(0, min(width, int(x0 + i * char_w)))
            cx1 = max(0, min(width, int(x0 + (i + 1) * char_w)))
            if cx1 > cx0:
                grid[y0:y1, cx0:cx1, :] = vec
    return (grid * 255.0).astype(np.uint8)


def stack_chargrid_rgb(
    image_rgb: np.ndarray[Any, Any],
    ocr_words: list[OcrWord],
    encs: dict[str, np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """Concatenate 3-channel Chargrid + 3-channel RGB -> 6-channel uint8 array [H, W, 6]."""
    height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    grid = build_chargrid(ocr_words, height, width, encs)
    return np.concatenate((grid, image_rgb), axis=2)
