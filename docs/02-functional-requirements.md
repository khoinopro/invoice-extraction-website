# 02 — Functional Requirements

## FR-1 Upload
- FR-1.1 Accept PDF (≤ 20 MB, ≤ 20 pages); optional PNG/JPG.
- FR-1.2 Drag-and-drop + multi-file batch.
- FR-1.3 Validate MIME/magic bytes; reject encrypted or corrupt PDFs with clear error.

## FR-2 Pre-processing
- FR-2.1 Render each page to PNG (200–300 DPI) via PyMuPDF.
- FR-2.2 Text-layer PDFs: reuse embedded text; scanned: run OCR with the engine each model uses (PaddleOCR for YOLOv8x/LayoutLMv3, RapidOCR for Qwen3-VL/Gemma4).

## FR-3 Model inference
- FR-3.1 User selects model: `Gemma4`, `Qwen3VL`, `LayoutLMv3`, or `YOLOv8x`(+OCR). No router: only one invoice type is supported.
- FR-3.2 Optional "Compare" mode runs several models and shows results side by side.
- FR-3.3 Each model adapter returns the **same unified JSON** (see 06).
- FR-3.4 Jobs are async: statuses `queued → processing → done | failed`.

## FR-4 Output
- FR-4.1 Key fields: `{field_name, value, bbox, page, confidence, source_model}`
  (document_id, date_issue, date_due, purchase_order_id, terms, currency, sender/recipient name/address, vendor_phone, sender_vat_id, tax_name, tax_amount, amount_total_base, amount_total_tax, amount_due, …).
- FR-4.2 Line items table (description, qty, unit price, amount).
- FR-4.3 Overlay viewer: click a field → highlight bbox on page. Per model, deliver the two outputs shown in `desired_output/`: (a) **key-value JSON** and (b) **annotated image** (label + boundary box + confidence score).
- FR-4.4 Show raw JSON tab and latency/model metadata.
- FR-4.5 **Validation & warnings** (computed after extraction, shown as badges next to fields and a summary banner):
  - `amount_total_base + tax_amount ≈ amount_total_tax` (tolerance 0.01)
  - `sum(line_items.amount) ≈ amount_total_base`
  - `quantity × unit_price ≈ amount` per line item
  - `amount_due ≤ amount_total_tax`; `date_due ≥ date_issue`
  - required fields missing (`document_id`, `date_issue`, `amount_total_tax`) or low confidence (< 0.5)
  - Warnings are stored in `extraction_results.warnings` (jsonb) and re-evaluated after the user edits a value.

## FR-5 Review & correction
- Edit value, redraw bbox, mark `verified`. Corrections stored for future fine-tuning.

## FR-6 Storage & history
- Persist PDF, page images, raw model output, final JSON, normalized rows.
- Searchable list: filter by vendor, date, amount, status, model.

## FR-7 Export / API
- JSON, CSV, XLSX download; REST endpoints `POST /documents`, `GET /documents/{id}`, `GET /documents/{id}/result`; optional webhook on completion.

## FR-8 Accounts
- Sign up/login, each user sees only their documents.
