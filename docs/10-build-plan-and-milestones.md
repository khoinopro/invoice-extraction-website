# 10 — Build Plan & Milestones

| Phase | Goal | Deliverables |
|---|---|---|
| **M0 — Foundations** (3–4 d) | Repo + contracts | Monorepo, unified JSON schema, Supabase project, DB migrations, docker-compose |
| **M1 — Model adapters** (1–2 wk) | Notebooks → importable code | `ModelAdapter` for Gemma4, Qwen3VL, LayoutLMv3, YOLOv8x(+OCR); CLI `python run.py invoice.pdf --model gemma4` printing unified JSON; parity check with notebook outputs |
| **M2 — API + queue** (1 wk) | Async backend | Upload endpoint, storage, jobs, Celery worker, status endpoint, result persistence |
| **M3 — Frontend MVP** (1 wk) | End-to-end demo | Auth, upload page, job progress, result page (fields table + bbox overlay + raw JSON), history |
| **M4 — Review & export** (1 wk) | Usable product | Field editing, verified flag, corrections table, CSV/JSON/XLSX export |
| **M5 — Compare** (1 wk) | Multi-model | Compare view across models, latency/accuracy metadata |
| **M6 — Hardening** (1 wk) | Production-ready | RLS audit, rate limits, retention, monitoring, load test, CI/CD, deploy |
| **M7 — Post-launch** | Improve | Webhooks, integrations, active learning from corrections |

## Suggested order of first tasks
1. Convert `Gemma4.ipynb` Steps 3–6 into `apps/worker/models/gemma4.py`.
2. Define pydantic schema (`packages/schema`).
3. Build CLI → verify against notebook sample.
4. Then API → UI.

## Risks
| Risk | Mitigation |
|---|---|
| VRAM too small for 4 models | Lazy load, one VLM at a time, 4-bit, queue |
| VLM slow / loops | Existing anti-loop + multi-pass, timeouts |
| Inconsistent outputs between models | Normalizer + schema validation |
| Weights too large for git | LFS / bucket download |
| Scanned/low-quality PDFs | Image preprocessing (deskew, denoise) |
