# 07 — Security & Auth

## Authentication
- Supabase Auth (email + Google OAuth); JWT sent to FastAPI, verified on every request.
- API keys (hashed) for programmatic access; per-key rate limits.

## Authorization
- Postgres **Row-Level Security**: `user_id = auth.uid()` on all tables.
- Storage bucket private; access only through short-lived signed URLs (≤ 15 min).
- Worker uses the service-role key (never exposed to the browser).

## Upload safety
- Check magic bytes, size/page limits; sanitize filenames; store under generated UUID paths.
- Optional antivirus scan (ClamAV); render PDFs in a sandboxed process (PyMuPDF, no JS execution).

## Model/inference safety
- Prompt-injection: invoice text is *data*; VLM prompts use strict JSON-only output and schema validation; never execute model output.
- Cap generation tokens/time (anti-loop stop criteria already in notebooks).

## Data protection
- TLS everywhere; encryption at rest (Supabase/S3 SSE).
- Retention policy + user "delete my data" (removes DB rows and files).
- Don't log field values; redact PII in logs.

## Secrets & ops
- Env vars via secret manager; `.env` gitignored; separate keys per environment.
- Dependabot + dependency/audit scan in CI; CORS restricted to the web origin.
