# 01 — Product Overview

## Vision
Turn invoice PDFs into structured, searchable data in seconds using four fine-tuned document-AI models.

## Target users
- **Accountant / finance staff** — uploads invoices, reviews and corrects values.
- **Developer / integrator** — consumes extracted data via API/webhook.
- **ML team (you)** — compares models side by side on real documents.

## Core user flow
1. Upload invoice PDF (single or batch).
2. System renders pages → images, runs the selected model pipeline.
3. UI shows the page with bbox overlays + a table `field name | value | confidence | page`.
4. User edits/approves values.
5. Result saved to DB (JSON + normalized rows), original PDF saved to storage.
6. Export as JSON/CSV or fetch via API.

## Scope
**In (MVP):** PDF upload, single-model inference, key-field + line-item output, overlay viewer, save to Supabase, history list, JSON/CSV export.
**Later:** multi-model compare/ensemble, human-review queue, webhooks, accounting integrations, active-learning feedback loop.
**Out:** training UI, handwriting recognition, non-invoice documents.

## Success metrics
- Field-level F1 ≥ target from the notebooks' Step 7 evaluation (set baseline per model).
- p95 latency per page: ≤ 8 s (YOLO/LayoutLMv3), ≤ 30 s (VLMs).
- ≥ 90% of invoices accepted by users with ≤ 2 corrections.
