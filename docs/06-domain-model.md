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
| `fields` | id, result_id, name, value, normalized_value, page_no, bbox (jsonb `[x0,y0,x1,y1]`), confidence, verified |
| `line_items` | id, result_id, row_no, description, quantity, unit_price, amount, bbox |
| `corrections` | id, field_id, old_value, new_value, user_id, created_at (training feedback) |

## Unified output JSON
Each detection uses the same shape as the YOLOv8x notebook output (`label`, `text`, `confidence`, `bbox`) plus `page`, so every model adapter can emit it directly.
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
    {"row": 1, "item_code": "VMRS:045-068-011", "item_description": "PACCAR OIL ELEMENT-CENTRIFUGAL",
     "item_quantity": "1.00", "item_uom": "Each", "item_amount": "73.5500", "item_amount_total": "73.55",
     "bbox": [112.5,685.0,1130.2,724.0], "page": 1}
  ],
  "warnings": [],
  "meta": {"latency_ms": 18400, "pages": 1}
}
```
- `text` keeps the raw OCR/model string; a parsed copy (`normalized_value`: ISO date, decimal, currency) is added by the normalizer and stored in `fields.normalized_value`.
- `bbox` = `[x0, y0, x1, y1]` in pixels of the rendered page image.

### Post-processing (needed — raw YOLO output is a flat, noisy list)
1. **Document-level labels** (`document_id`, `date_issue`, `date_due`, `terms`, `purchase_order_id`, `sender_*`, `recipient_*`, `tax_name`, `amount_total_base`, `amount_total_tax`, `amount_due`): keep **one** detection per label (highest confidence, or highest-confidence one outside the line-item area). Example: `amount_total_tax` appears 4× in the sample, including a line-item value (`66.99`).
2. **Line-item labels** (`item_code`, `item_description`, `item_quantity`, `item_uom`, `item_amount`, `item_amount_total`): group detections into rows by y-position overlap, then one object per row.
3. Drop detections below a confidence threshold (default 0.25) but keep them in `raw_output`.
4. Normalize amounts (`$301.30` → `301.30`), dates, phones.

### Field name list (reconcile across models)
Labels seen in YOLO output: `document_id, date_issue, date_due, terms, purchase_order_id, sender_name, sender_address, sender_phone, sender_vat_id, recipient_name, recipient_address, tax_name, amount_total_base, amount_total_tax, amount_due, item_code, item_description, item_quantity, item_uom, item_amount, item_amount_total`.
`Gemma4.ipynb` uses `vendor_phone`, `recipient_delivery_*`, `language`, `document_type`, `currency`, etc. → **the adapters must map each model's labels to one canonical list** (TODO: confirm with Qwen3-VL / LayoutLMv3 outputs).

## Storage layout
```
bucket invoices/{user_id}/{document_id}/original.pdf
                                      /pages/page-1.png
                                      /overlays/{model}-page-1.png
                                      /results/{job_id}.json
```
