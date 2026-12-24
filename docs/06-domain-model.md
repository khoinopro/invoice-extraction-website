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

Label aliases to map in adapters: YOLO `sender_phone` → `vendor_phone`. Any label outside this list is dropped (kept in `raw_output`).

## Unified output JSON
Each detection uses the same shape as the YOLOv8x output (`label`, `text`, `confidence`, `bbox`) plus `page`, so every adapter can emit it directly.
```json
{
  "document_id": "uuid",
  "model": "yolov8x", "model_version": "best.pt",
  "fields": [
    {"label": "document_id", "text": "CPI007556576", "confidence": 0.984, "bbox": [414.0,111.6,606.7,134.9], "page": 1},
    {"label": "date_issue",  "text": "05/31/2025",   "confidence": 0.920, "bbox": [967.0,103.0,1060.9,118.7], "page": 1},
    {"label": "amount_due",  "text": "$301.30",      "confidence": 0.928, "bbox": [1067.4,1590.1,1127.8,1604.0], "page": 1}
  ],
  "line_items": [
    {"row": 1, "page": 1,
     "item_code": {"text": "VMRS:045-068-011", "bbox": [113.1,685.0,264.0,724.0], "confidence": 0.957},
     "item_description": {"text": "PACCAR OIL ELEMENT-CENTRIFUGAL", "bbox": [306.4,685.2,616.0,699.8], "confidence": 0.294},
     "item_quantity": {"text": "1.00", "bbox": [838.2,685.2,870.5,699.6], "confidence": 0.948},
     "item_uom": {"text": "Each", "bbox": [658.8,685.4,696.7,699.2], "confidence": 0.499},
     "item_amount": {"text": "73.5500", "bbox": [918.5,685.2,979.7,699.2], "confidence": 0.776},
     "item_amount_total": {"text": "73.55", "bbox": [1088.4,685.3,1129.7,699.5], "confidence": 0.970}}
  ],
  "warnings": [],
  "meta": {"latency_ms": 18400, "pages": 1}
}
```
- `text` is the raw string; the normalizer adds `normalized_value` (ISO date, decimal, currency, phone).
- `bbox` = `[x0, y0, x1, y1]` in pixels of the rendered page image.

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
