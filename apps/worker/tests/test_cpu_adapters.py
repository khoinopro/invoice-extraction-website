from __future__ import annotations

from pathlib import Path

import numpy as np

from worker.models.chargrid import CHARGRID_CHARACTERS, create_encodings, stack_chargrid_rgb
from worker.models.layoutlmv3 import load_label_config, ocr_words_to_layoutlm_boxes
from worker.models.yolov8x import extract_text_inside_box
from worker.pipeline.ocr import OcrWord


def test_chargrid_6channel_stacking() -> None:
    encs = create_encodings(CHARGRID_CHARACTERS)
    assert len(encs) == len(CHARGRID_CHARACTERS) + 1
    img_rgb = np.full((100, 80, 3), 255, dtype=np.uint8)
    words = [OcrWord(text="INV-1", bbox=[10, 20, 60, 35], confidence=0.99)]
    stacked = stack_chargrid_rgb(img_rgb, words, encs)
    assert stacked.shape == (100, 80, 6)
    assert stacked.dtype == np.uint8
    # Chargrid channels (0..2) non-zero inside text box, zero outside
    assert stacked[25, 15, :3].sum() > 0
    assert stacked[0, 0, :3].sum() == 0
    # RGB channels (3..5) preserved
    assert int(stacked[0, 0, 3]) == 255


def test_extract_text_inside_box() -> None:
    words = [
        OcrWord(text="CPI007556576", bbox=[415, 112, 605, 134], confidence=0.98),
        OcrWord(text="Unrelated", bbox=[10, 10, 80, 30], confidence=0.95),
    ]
    text = extract_text_inside_box([414, 111, 607, 135], words)
    assert text == "CPI007556576"


def test_ocr_words_to_layoutlm_boxes() -> None:
    words = [OcrWord(text="05/31/2025", bbox=[640, 832, 960, 998], confidence=0.95)]
    tokens, boxes = ocr_words_to_layoutlm_boxes(words, width=1280, height=1664)
    assert tokens == ["05/31/2025"]
    assert boxes == [[500, 500, 750, 599]]


def test_real_label_config_if_present() -> None:
    cfg_path = (
        Path(__file__).resolve().parents[3]
        / "model weight"
        / "LayoutLMv3"
        / "label_config.json"
    )
    if cfg_path.exists():
        id2label = load_label_config(cfg_path)
        assert len(id2label) == 49
        assert id2label[0] == "O"
        assert "B-document_id" in id2label.values()
        assert "B-item_amount_total" in id2label.values()
