# 09 — Integrations

## Storage / DB
- **Supabase**: Postgres (tables in 06), Storage (private bucket), Auth, Realtime (job status push).
- **AWS S3 alternative**: `StorageBackend` interface with `put/get/signed_url/delete`; implementations `SupabaseStorage`, `S3Storage` (boto3).

## OCR
- **PaddleOCR** → YOLOv8x (read text inside detected boxes) and LayoutLMv3 (word tokens + boxes).
- **RapidOCR** → Qwen3-VL and Gemma4 (bbox refinement, notebook Step 6).
- No Tesseract. Both engines output words + boxes in the same pixel space as page images, behind one `OcrEngine` interface (`paddle`, `rapid`) so each model adapter declares which engine it needs.
- Note: PaddleOCR (paddlepaddle) and RapidOCR (onnxruntime) have different dependencies; keep them in separate worker images or venvs to avoid conflicts with the torch/unsloth stack.

## Model weights
- Hugging Face Hub base models:
  - `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit` (Gemma4-E4B LoRA)
  - `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit` (Qwen3-VL-8B LoRA)
  - `microsoft/layoutlmv3-base` (LayoutLMv3 `ModelModule` backbone)
- Our fine-tuned weights (`final_adapter_v1`, `final_adapter`, `model.bin` + `label_config.json`, `best.pt`) pulled from private storage at worker startup.

## Outbound
- **Webhook** `POST` on `job.done` / `job.failed` with HMAC signature.
- **Export**: JSON, CSV, XLSX.
- **Future**: QuickBooks/Xero/Odoo push, email-in (forward invoices to an inbox address), Google Drive import.

## Internal API contract (summary)
| Method | Path | Description |
|---|---|---|
| POST | `/api/documents` | multipart upload + `model` param → `{document_id, job_id}` |
| GET | `/api/jobs/{id}` | status/progress |
| GET | `/api/documents/{id}/result` | unified JSON |
| PATCH | `/api/fields/{id}` | correct a value |
| GET | `/api/documents` | list/search |
| GET | `/api/documents/{id}/export?format=csv` | export |
