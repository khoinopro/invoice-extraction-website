# 06 — Domain Model

## Entities
```mermaid
erDiagram
  USERS ||--o{ DOCUMENTS : owns
  DOCUMENTS ||--o{ PAGES : has
  DOCUMENTS ||--o{ JOBS : triggers
  JOBS ||--|| EXTRACTION_RESULTS : produces
  EXTRACTION_RESULTS ||--o{ FIELDS : contains
  EXTRACTION_RESULTS ||--o{ LINE_ITEMS : contains
  FIELDS ||--o{ CORRECTIONS : "edited by"
```

## Tables (Postgres)
| Table | Key columns |
|---|---|
| `documents` | id, user_id, filename, storage_path, page_count, status, created_at |
| `pages` | id, document_id, page_no, image_path, width, height |
| `jobs` | id, document_id, model (`gemma4|qwen3vl|layoutlmv3|yolov8x`), model_version, status, error, started_at, finished_at, latency_ms |
| `extraction_results` | id, job_id, raw_output (jsonb), final_json (jsonb), warnings (jsonb: `[{rule, severity, field, message}]`), overlay_path |
| `fields` | id, result_id, label (one of the 18 general fields), text, normalized_value, page_no, bbox (jsonb `[x0,y0,x1,y1]`), confidence, verified |
| `line_items` | id, result_id, row_no, item_code, item_description, item_quantity, item_uom, item_amount, item_amount_total, bbox, page_no |
| `corrections` | id, field_id, old_value, new_value, user_id, created_at (training feedback) |

## Canonical field list (final)
**General fields (18)** — appear once per document:
`date_due`, `date_issue`, `purchase_order_id`, `document_id`, `terms`, `tax_amount`, `sender_vat_id`, `tax_name`, `amount_due`, `amount_total_tax`, `amount_total_base`, `recipient_delivery_address`, `recipient_delivery_name`, `recipient_address`, `recipient_name`, `vendor_phone`, `sender_address`, `sender_name`

**Line-item fields (6)** — repeat once per table row (complex table, multiple rows):
`item_code`, `item_description`, `item_quantity`, `item_uom`, `item_amount`, `item_amount_total`

Label aliases to map in adapters: `sender_phone` → `vendor_phone` (YOLO, Gemma4); LayoutLMv3 labels carry a BIO prefix (`B-date_issue`, `I-...`) → strip it and merge consecutive tokens. Any label outside this list is dropped (kept in `raw_output`). Gemma4 also emits `document_type`, `language`, `currency`, `tax_rate`, `sender_email`, `item_tax`; these are optional extras (not in the 18+6 list) and ignored in the MVP.

## Unified output JSON
Each detection uses the same shape as the YOLOv8x output (`label`, `text`, `confidence`, `bbox`) plus `page`, so every adapter can emit it directly.
```json
{
  "document_id": "uuid",
  "model": "yolov8x", "model_version": "best.pt",
  "fields": [
    {"label": "document_id", "text": "CPI007556576", "confidence": 0.984, "bbox": [0.325,0.068,0.476,0.082], "page": 1},
    {"label": "date_issue",  "text": "05/31/2025",   "confidence": 0.920, "bbox": [0.758,0.062,0.832,0.072], "page": 1},
    {"label": "amount_due",  "text": "$301.30",      "confidence": 0.928, "bbox": [0.837,0.964,0.885,0.972], "page": 1}
  ],
  "line_items": [
    {"row": 1, "page": 1,
     "item_code": {"text": "VMRS:045-068-011", "bbox": [0.089,0.415,0.207,0.439], "confidence": 0.957},
     "item_description": {"text": "PACCAR OIL ELEMENT-CENTRIFUGAL", "bbox": [0.240,0.415,0.483,0.424], "confidence": 0.294},
     "item_quantity": {"text": "1.00", "bbox": [0.657,0.415,0.683,0.424], "confidence": 0.948},
     "item_uom": {"text": "Each", "bbox": [0.517,0.415,0.546,0.424], "confidence": 0.499},
     "item_amount": {"text": "73.5500", "bbox": [0.720,0.415,0.768,0.424], "confidence": 0.776},
     "item_amount_total": {"text": "73.55", "bbox": [0.854,0.415,0.886,0.424], "confidence": 0.970}}
  ],
  "warnings": [],
  "meta": {"latency_ms": 18400, "pages": 1}
}
```
- `text` is the raw string; the normalizer adds `normalized_value` (ISO date, decimal, currency, phone).
- `bbox` = `[x0, y0, x1, y1]` **normalized to 0–1** relative to the rendered page image (see next section). Example values assume a 1275×1650 page.

## Bounding-box coordinate spaces (why we keep bbox but normalize it)
Bbox is **kept** — it is needed for the annotated-image output and the click-to-highlight viewer. But models use different coordinate spaces, so each adapter converts to one canonical space before saving:

| Model | Raw bbox space | Conversion to canonical |
|---|---|---|
| YOLOv8x | pixels of the input image (`xyxy`) | `x/W`, `y/H` |
| LayoutLMv3 | `box_2d` on a **0–1000** grid (LayoutLM normalization) | `v/1000` |
| Qwen3-VL / Gemma4 | model-specific (to be confirmed from notebooks; commonly 0–1000 or pixels) | adapter documents and converts |

- **Canonical = `[x0, y0, x1, y1]` floats in 0–1, relative to the page image.** Resolution-independent; the UI multiplies by displayed width/height. `pages.width/height` store the pixel size for exports.
- Keep the model's original bbox in `raw_output` for debugging.
- Because LayoutLMv3's 0–1000 grid is a stretch to the page, `x/1000 × W` and `y/1000 × H` map back to pixels (not a square scale).

## Post-processing (raw model output is a flat, noisy list)
1. **General fields**: keep one detection per label (highest confidence, outside the table area). Exception: multi-line values (addresses) may merge several lines. E.g. `amount_total_tax` appears 4× in the YOLO sample, one of them a line-item value (`66.99`).
2. **Line-item fields**: group detections into rows by y-overlap, then one object per row. Rows with fewer than 2 fields are discarded or flagged.
3. Drop detections below confidence threshold (default 0.25) but keep them in `raw_output`.
4. Normalize amounts (`$301.30` → `301.30`), dates, phones; then run validation (FR-4.5).

## Storage layout
```
bucket invoices/{user_id}/{document_id}/original.pdf
                                      /pages/page-1.png
                                      /overlays/{model}-page-1.png
                                      /results/{job_id}.json
```
