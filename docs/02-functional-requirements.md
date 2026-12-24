# 02 — Functional Requirements

## FR-1 Upload
- FR-1.1 Accept PDF (≤ 20 MB, ≤ 20 pages); optional PNG/JPG.
- FR-1.2 Drag-and-drop + multi-file batch.
- FR-1.3 Validate MIME/magic bytes; reject encrypted or corrupt PDFs with clear error.

## FR-2 Pre-processing
- FR-2.1 Render each PDF page to PNG via PyMuPDF: 300 DPI for LayoutLMv3 (`fitz.Matrix(300/72)`), resized to `1280×1664` (`LANCZOS4`) for YOLOv8x, and capped at `640×960` pixels (OOM fallback `512×768`, `384×640`) for Gemma4/Qwen3-VL.
- FR-2.2 Run model-specific OCR: **PaddleOCR** (`use_angle_cls=True, lang='en'`) for YOLOv8x (required on every page to build the 3-channel Chargrid + read box text) and LayoutLMv3 (word tokens + 0–1000 boxes); **RapidOCR** (`rapidocr-onnxruntime`) for Gemma4 and Qwen3-VL (post-inference bbox refinement). No Tesseract.

## FR-3 Model inference
- FR-3.1 User selects model: `Gemma4`, `Qwen3VL`, `LayoutLMv3`, or `YOLOv8x`(+OCR). No router: only one invoice type is supported.
- FR-3.2 Optional "Compare" mode runs several models and shows results side by side.
- FR-3.3 Each model adapter returns the **same unified JSON** (see 06).
- FR-3.4 Jobs are async: statuses `queued → processing → done | failed`.

## FR-4 Output
- FR-4.1 General fields (18 canonical fields): `{label, text, normalized_value, bbox, page, confidence}` — `document_id`, `date_issue`, `date_due`, `purchase_order_id`, `terms`, `sender_name`, `sender_address`, `vendor_phone`, `sender_vat_id`, `recipient_name`, `recipient_address`, `recipient_delivery_name`, `recipient_delivery_address`, `tax_name`, `tax_amount`, `amount_total_base`, `amount_total_tax`, `amount_due`.
- FR-4.2 Line items table (6 canonical fields per row): `item_code`, `item_description`, `item_quantity`, `item_uom`, `item_amount`, `item_amount_total`.
- FR-4.3 Overlay viewer: click a field → highlight bbox on page. Per model, deliver the two outputs shown in `desired_output/`: (a) **key-value JSON** and (b) **annotated image** (label + boundary box + confidence score).
- FR-4.4 Show raw JSON tab and latency/model metadata.
- FR-4.5 **Validation & warnings** (computed after extraction, shown as badges next to fields and a summary banner):
  - `amount_total_base + amount_total_tax ≈ amount_due` (tolerance 0.01; note if an administrative fee or rounding explains a small diff)
  - `sum(line_items.item_amount_total) ≈ amount_total_base`
  - `item_quantity × item_amount ≈ item_amount_total` per line item
  - `date_due ≥ date_issue`
  - required fields missing (`document_id`, `date_issue`, `amount_due`) or low confidence (< 0.5)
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
