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
```json
{
  "document_id": "uuid",
  "model": "gemma4", "model_version": "final_adapter_v1",
  "language": "en", "document_type": "invoice", "currency": "USD",
  "fields": [
    {"name": "document_id",  "value": "INV-1042", "page": 1, "bbox": [120,80,260,104], "confidence": 0.93},
    {"name": "date_issue",   "value": "2024-03-01", "page": 1, "bbox": [...], "confidence": 0.9},
    {"name": "amount_due",   "value": "1250.00", "page": 1, "bbox": [...], "confidence": 0.88}
  ],
  "line_items": [
    {"description": "Widget", "quantity": 2, "unit_price": 100.0, "amount": 200.0, "bbox": [...]}
  ],
  "meta": {"latency_ms": 18400, "pages": 1}
}
```
Field names follow the DocILE list in `Gemma4.ipynb` (`EXPECTED_FIELDS`).

## Storage layout
```
bucket invoices/{user_id}/{document_id}/original.pdf
                                      /pages/page-1.png
                                      /overlays/{model}-page-1.png
                                      /results/{job_id}.json
```
