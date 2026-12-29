# ruff: noqa: E501
from __future__ import annotations

import json
import re
from copy import deepcopy
from difflib import SequenceMatcher
from typing import Any

from invoice_schema import normalize_for_eval

from worker.pipeline.ocr import OcrWord

IMAGE_MAX_PIXELS_CANDIDATES: tuple[int, ...] = (640 * 960, 512 * 768, 384 * 640)

COMPACT_RULES = (
    "Return exactly one compact JSON object and nothing else. Use only the allowed visible keys. "
    "Recover every allowed field or row cell that is visibly present in the invoice with best "
    "effort. Do not leave a visibly present allowed field blank and do not omit it unless it is "
    "truly absent or unreadable. No markdown, no explanation, no null placeholders, and no "
    "duplicated rows. bbox must be [x1, y1, x2, y2] or null, and page is 1-based. Keep "
    "metadata-only values such as document_type, currency, and language under metadata."
)

IDENTITY_PROMPT = f"""{COMPACT_RULES}

Task: extract only header / identity / contact fields in compact DocILE-style JSON.
Allowed fields: document_id, date_issue, date_due, purchase_order_id, terms, sender_name, sender_address, recipient_name, recipient_address, recipient_delivery_name, recipient_delivery_address, vendor_phone.

Return this shape:
{{
  "fields": {{
    "<visible_field_name>": {{"text": "...", "bbox": [x1, y1, x2, y2], "page": 1}}
  }},
  "metadata": {{"document_type": "...", "currency": "...", "language": "...", "original_filename": "...", "page_count": 1}}
}}
Only include keys that are clearly visible. Omit missing fields.
"""

AMOUNTS_PROMPT = f"""{COMPACT_RULES}

Task: extract only the grand totals / balance-summary region.
Allowed fields: amount_due, amount_total_tax, amount_total_base.
Do not include tax rows or line items.

Return this shape:
{{
  "fields": {{
    "<visible_total_field>": {{"text": "...", "bbox": [x1, y1, x2, y2], "page": 1}}
  }},
  "metadata": {{"currency": "...", "document_type": "..."}}
}}
"""

TAX_DETAILS_PROMPT = f"""{COMPACT_RULES}

Task: extract only the tax / VAT summary block.
Allowed fields: tax_name, tax_amount, sender_vat_id.
Do not include grand totals or line-item fields.

Return this shape:
{{
  "tax_rows": [
    {{
      "<visible_tax_field>": {{"text": "...", "bbox": [x1, y1, x2, y2], "page": 1}}
    }}
  ],
  "metadata": {{"currency": "...", "document_type": "..."}}
}}
Each tax row may contain `tax_name`, `tax_amount`, and `sender_vat_id` when visible. Omit missing keys and do not repeat the same row twice.
"""

LINE_ITEMS_PROMPT = f"""{COMPACT_RULES}

Task: extract only invoice line items.
Allowed fields: item_code, item_description, item_uom, item_quantity, item_amount, item_amount_total.

Return this shape:
{{
  "line_items": [
    {{
      "line_item_id": 0,
      "page": 1,
      "fields": {{"<visible_line_item_field>": {{"text": "...", "bbox": [x1, y1, x2, y2]}}}}
    }}
  ],
  "line_item_headers": []
}}
Use one object per visible row. Include only visible fields and stop once all visible rows are covered.
"""

FOUR_PASS_SPECS: tuple[tuple[str, str, int], ...] = (
    ("identity", IDENTITY_PROMPT, 1024),
    ("amounts", AMOUNTS_PROMPT, 320),
    ("tax_details", TAX_DETAILS_PROMPT, 384),
    ("line_items", LINE_ITEMS_PROMPT, 1400),
)


def clean_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        return [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None


def try_parse_json(raw_text: str) -> dict[str, Any]:
    """Parse VLM JSON output, stripping markdown fences and recovering truncated endings."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    if start == -1:
        return {}
    candidate = text[start:]

    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    # Prefer json_repair if installed (handles mid-string/mid-key truncation)
    try:
        import json_repair

        repaired_obj = json_repair.loads(candidate)
        if isinstance(repaired_obj, dict):
            return repaired_obj
    except Exception:
        pass

    # Fallback: trim back to each closing brace/bracket from the right and close remaining opens
    for cut in range(len(candidate), 0, -1):
        if candidate[cut - 1] not in ("}", "]"):
            continue
        prefix = candidate[:cut].rstrip(", \n\r\t")
        open_braces = prefix.count("{") - prefix.count("}")
        open_brackets = prefix.count("[") - prefix.count("]")
        if open_braces < 0 or open_brackets < 0:
            continue
        attempt = prefix + ("]" * open_brackets) + ("}" * open_braces)
        try:
            parsed = json.loads(attempt)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {}


def merge_four_pass_docile(
    identity_part: dict[str, Any],
    amount_part: dict[str, Any],
    tax_part: dict[str, Any],
    line_part: dict[str, Any],
    *,
    page_no: int = 1,
) -> dict[str, Any]:
    """Merge the 4 compact VLM pass outputs into a DocILE-style dict."""
    field_extractions: list[dict[str, Any]] = []
    seen_fields: set[tuple[str, str]] = set()

    for part in (identity_part, amount_part):
        fields_obj = part.get("fields")
        if not isinstance(fields_obj, dict):
            continue
        for key, val in fields_obj.items():
            if not isinstance(val, dict):
                continue
            text = str(val.get("text", "")).strip()
            if not text:
                continue
            dedupe = (str(key), text)
            if dedupe in seen_fields:
                continue
            seen_fields.add(dedupe)
            field_extractions.append(
                {
                    "fieldtype": str(key),
                    "text": text,
                    "bbox": clean_bbox(val.get("bbox")),
                    "page": page_no,
                    "line_item_id": None,
                    "score": None,
                }
            )

    tax_rows = tax_part.get("tax_rows")
    if isinstance(tax_rows, list):
        for row in tax_rows:
            if not isinstance(row, dict):
                continue
            for key, val in row.items():
                if not isinstance(val, dict):
                    continue
                text = str(val.get("text", "")).strip()
                if not text:
                    continue
                dedupe = (str(key), text)
                if dedupe in seen_fields:
                    continue
                seen_fields.add(dedupe)
                field_extractions.append(
                    {
                        "fieldtype": str(key),
                        "text": text,
                        "bbox": clean_bbox(val.get("bbox")),
                        "page": page_no,
                        "line_item_id": None,
                        "score": None,
                    }
                )

    line_item_extractions: list[dict[str, Any]] = []
    raw_items = line_part.get("line_items")
    if isinstance(raw_items, list):
        for idx, row in enumerate(raw_items):
            if not isinstance(row, dict):
                continue
            row_fields = row.get("fields")
            if not isinstance(row_fields, dict):
                continue
            li_id = int(row.get("line_item_id", idx))
            for key, val in row_fields.items():
                if not isinstance(val, dict):
                    continue
                text = str(val.get("text", "")).strip()
                if not text:
                    continue
                line_item_extractions.append(
                    {
                        "fieldtype": str(key),
                        "text": text,
                        "bbox": clean_bbox(val.get("bbox")),
                        "page": page_no,
                        "line_item_id": li_id,
                        "score": None,
                    }
                )

    return {
        "field_extractions": field_extractions,
        "line_item_extractions": line_item_extractions,
        "line_item_headers": [],
    }


def _match_text_to_ocr(
    target_text: str,
    ocr_words: list[OcrWord],
    *,
    min_score: float = 0.65,
) -> tuple[OcrWord, float] | None:
    target_norm = normalize_for_eval(target_text)
    if not target_norm:
        return None
    best_word: OcrWord | None = None
    best_score = 0.0
    for word in ocr_words:
        cand_norm = normalize_for_eval(word.text)
        if not cand_norm:
            continue
        if target_norm == cand_norm:
            score = 1.0
        elif target_norm in cand_norm or cand_norm in target_norm:
            score = max(0.85, SequenceMatcher(None, target_norm, cand_norm).ratio())
        else:
            score = SequenceMatcher(None, target_norm, cand_norm).ratio()
        if score > best_score:
            best_score = score
            best_word = word
    if best_word is None or best_score < min_score:
        return None
    return best_word, round(best_score, 4)


def refine_docile_bboxes_with_ocr(
    docile_payload: dict[str, Any],
    ocr_words: list[OcrWord],
) -> dict[str, Any]:
    """Snap VLM predictions to RapidOCR pixel boxes and attach _ocr_match_score."""
    refined = deepcopy(docile_payload)
    if not ocr_words:
        return refined

    for section in ("field_extractions", "line_item_extractions"):
        for item in refined.get(section, []):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            matched = _match_text_to_ocr(text, ocr_words)
            if matched is None:
                continue
            word, score = matched
            item["_bbox_model_raw"] = item.get("bbox")
            item["bbox"] = list(word.bbox)
            item["_ocr_match_text"] = word.text
            item["_ocr_match_score"] = score
    return refined


def make_repetition_stopping_criteria(
    prompt_length: int,
    *,
    window: int = 48,
    repeats: int = 3,
    check_after: int = 96,
) -> Any:
    """Create a Transformers StoppingCriteria that halts generation on looping tails."""
    from transformers import StoppingCriteria

    class RepetitionStoppingCriteria(StoppingCriteria):  # type: ignore[misc]
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            gen_len = int(input_ids.shape[1]) - prompt_length
            min_len = max(check_after, window * repeats)
            if gen_len < min_len or gen_len % 16 != 0:
                return False
            generated = input_ids[0][-window * repeats :].tolist()
            chunks = [generated[i * window : (i + 1) * window] for i in range(repeats)]
            return all(chunk == chunks[0] for chunk in chunks[1:])

    return RepetitionStoppingCriteria()
