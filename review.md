# review.md — step log

## 2026-12-25 — Planning docs
- Goal: define product, architecture, deployment and workflow.
- Changes: `docs/00–12`, `AGENTS.md`, `.gitignore`, `runs.csv`.
- Verification: docs reviewed with user; no code yet.
- Next: M0 foundations (monorepo, schema, Supabase project).

## 2026-12-25 — Full docs audit against demo_notebook, finetuning, evaluate, desired_output, model weight
- Goal: align planning docs with actual fine-tuned model configs, inference pipelines, confidence scoring, and evaluation rules before starting implementation.
- Changes: `docs/00-README.md`, `02-functional-requirements.md`, `04-tech-stack.md`, `05-architecture.md`, `06-domain-model.md`, `08-infrastructure-and-devops.md`, `09-integrations.md`, `10-build-plan-and-milestones.md`, `11-acceptance-and-testing.md`.
- Key findings documented:
  - YOLOv8x uses 6-channel Chargrid+RGB input (`1664×1280`) and requires patched 6-channel `ultralytics`.
  - LayoutLMv3 `model.bin` is a custom `ModelModule` state_dict (`512/128` sliding window + `merge_spatial_tokens`); requires `label_config.json` (currently missing from `model weight/LayoutLMv3/`).
  - Gemma4 & Qwen3-VL use 4-pass compact prompts (`r=16, alpha=16`), greedy anti-loop decoding, OOM pixel fallback, and RapidOCR bbox refinement; Gemma4 `adapter_config.json` has a local ModelScope path that must be overridden at load.
  - Fixed FR-4.5 validation formula (`amount_total_base + amount_total_tax ≈ amount_due`, not `amount_total_tax` as grand total).
  - Documented per-model confidence score semantics and `IoU > 0.60` + fuzzy text evaluation.
- Verification: all reference folders inspected; git diff clean.
- Open issues / next: copy `label_config.json` and 6-ch `ultralytics` before M1; start M0 foundations.

## 2026-12-25 — Resolve pre-M1 model prerequisites
- Goal: vendor 6-channel patched `ultralytics` for YOLOv8x and verify `label_config.json` for LayoutLMv3.
- Changes: added `apps/worker/vendor/ultralytics/` (106 files, 1.08 MB — library code only, excluded 1.6 GB `dataset/`); updated `docs/00-README.md`, `docs/10-build-plan-and-milestones.md`.
- Verification: `model weight/LayoutLMv3/label_config.json` verified (49 BIO labels: `O` + `B-`/`I-` for all 18+6 canonical fields); `apps/worker/vendor/ultralytics/` copied cleanly without dataset or `__pycache__`.
- Open issues / next: ready to start M0 foundations (monorepo, `packages/schema`, Supabase migrations, `docker-compose.yml`).

## 2026-12-25 — M0.1 Shared schema (`packages/schema`)
- Goal: implement canonical 18+6 Pydantic v2 & TypeScript schema, 0–1 bbox helpers, value normalizer, FR-4.5 validator, and DocILE converter.
- Changes: `packages/schema/{pyproject.toml,invoice_schema/*.py,ts/index.ts,tests/test_schema.py}`, `.gitignore`.
- Verification: `pytest packages/schema/tests -v` (6 passed), `ruff check packages/schema` (all checks passed), `mypy --strict` (0 issues in 7 files).
- Open issues / next: M0.2 Supabase SQL migration + `.env.example`.

## 2026-12-25 — M0.2 Supabase SQL migration & env template
- Goal: define Postgres tables, RLS policies, and private `invoices` storage bucket policies matching docs 06 & 07.
- Changes: `supabase/migrations/0001_init.sql`, `.env.example`, `review.md`; added GitHub remote `origin` (`khoinopro/invoice-extraction-website`).
- Verification: SQL reviewed against `docs/06-domain-model.md` (18 general fields, 6 line-item fields, `warnings` jsonb, `model_registry`) and `docs/07-security-and-auth.md` (RLS enabled on all 8 tables + per-user storage folder policy).
- Open issues / next: push to `origin` (triggers Supabase GitHub migration deploy) and build M0.3 monorepo/docker-compose skeleton.

## 2026-12-25 — M0.3 Monorepo & local dev skeleton
- Goal: scaffold `apps/api` (FastAPI), `apps/worker` (Celery + `ModelAdapter` ABC), `apps/web` (Next.js strict TS), and `docker-compose.yml`.
- Changes: `apps/api/*`, `apps/worker/{pyproject.toml,Dockerfile.cpu,worker/*,tests/*}`, `apps/web/*`, `docker-compose.yml`, `packages/schema/invoice_schema/py.typed`.
- Verification: `pytest` (8/8 passed across schema, api, worker), `ruff check` (all passed), `mypy --strict` (0 issues across api & worker).
- Open issues / next: M0 complete! Next is M1 — implement the 4 fine-tuned model adapters + CLI (`scripts/run.py`) and verify against `desired_output/`.

## 2026-12-25 — M1.1 Shared worker pipeline utilities
- Goal: implement PDF rendering, PaddleOCR/RapidOCR interfaces, LayoutLMv3 spatial token merging, post-processing (general dedupe + y-overlap line-item grouping), and annotated overlay rendering.
- Changes: `apps/worker/worker/pipeline/{__init__,pdf,ocr,spatial_merge,postprocess,overlay}.py`, `apps/worker/tests/test_pipeline.py`, `apps/worker/pyproject.toml`.
- Verification: `pytest` (11/11 passed), `ruff check` (clean), `mypy --strict` (0 issues).
- Open issues / next: M1.2 YOLOv8x (6-ch Chargrid + vendored ultralytics) & LayoutLMv3 (`ModelModule` + `label_config.json`) adapters.

## 2026-12-25 — M1.2 CPU model adapters (YOLOv8x & LayoutLMv3)
- Goal: port YOLOv8x (6-ch Chargrid+RGB + vendored ultralytics + PaddleOCR) and LayoutLMv3 (`ModelModule` + `label_config.json` + sliding window 512/128 + spatial merge) behind `ModelAdapter`.
- Changes: `apps/worker/worker/models/{chargrid,yolov8x,layoutlmv3}.py`, `apps/worker/tests/test_cpu_adapters.py`, `apps/worker/pyproject.toml`.
- Verification: `pytest` (15/15 passed, including real 49-class `label_config.json` check), `ruff check` (clean), `mypy --strict` (0 issues in 16 files).
- Open issues / next: M1.3 Gemma4 & Qwen3-VL 4-pass adapters + M1.4 CLI (`scripts/run.py`).

## 2026-12-25 — M1.3–M1.4 VLM adapters (Gemma4, Qwen3-VL), registry, and CLI
- Goal: port Gemma4-E4B and Qwen3-VL-8B 4-pass compact anti-loop adapters with RapidOCR bbox refinement, add model registry, and build CLI `scripts/run.py`.
- Changes: `apps/worker/worker/models/{vlm_common,gemma4,qwen3vl,registry}.py`, `scripts/run.py`, `apps/worker/tests/test_vlm_and_registry.py`, `apps/worker/pyproject.toml`.
- Verification: `pytest` (18/18 passed), `ruff check` (clean), `mypy --strict` (0 issues across worker & CLI).
- Open issues / next: M1 complete! Next is M2 — FastAPI upload/jobs/result endpoints + Supabase storage/DB persistence + Celery task wiring.

## 2026-12-25 — M2 FastAPI backend, Supabase persistence, and Celery worker tasks
- Goal: implement authenticated REST API (upload, list, job status, result + signed URLs, field edit + FR-4.5 re-validation, JSON/CSV export) and Celery CPU/GPU extraction tasks.
- Changes: `apps/api/app/{auth,storage,db,queue,routes,main}.py`, `apps/api/tests/test_api.py`, `apps/worker/worker/tasks.py`, `apps/{api,worker}/pyproject.toml`.
- Verification: `pytest` (20/20 passed including magic-byte validation, FR-4.5 edit re-validation, JSON/CSV export, and cross-user isolation), `ruff check` (clean), `mypy --strict` (0 issues across api & worker).
- Open issues / next: M2 complete! Next is M3 — Next.js frontend MVP (Supabase Auth, upload page, job progress, fields table + bbox overlay + raw JSON + edit/export).

## 2026-12-25 — M3 Next.js Frontend MVP (`apps/web`)
- Goal: build complete end-to-end web UI (Supabase Auth, upload + model selector, job status polling, interactive SVG bbox overlay, editable 18-field table with FR-4.5 warning badges, 6-column line items table, raw JSON tab, JSON/CSV export).
- Changes: `apps/web/{package.json,src/lib/{supabase,api}.ts,src/components/{AuthPanel,UploadBar,OverlayViewer,ResultPanel}.tsx,src/app/{globals.css,layout.tsx,page.tsx}}`.
- Verification: `npm --prefix apps/web run typecheck` (0 errors) and `npm --prefix apps/web run build` (compiled & prerendered cleanly).
- Open issues / next: upgrade `next` from `15.1.0` to patched `15.x` before Vercel deploy (CVE-2025-66478 warning); ready for M4/M5 (compare view) or M6 (Vercel + Render + Modal deployment & GitHub Actions CI).

## 2026-12-29 — M6 Cloud deployment configs (Modal GPU, Render, Vercel, CI) & worker fixes
- Goal: add production deployment blueprints (Modal L4 GPU worker, Render API/CPU worker/Redis, GitHub Actions CI), upgrade Next.js to patched `15.5.x`, and ship PaddleOCR v3 / overlay / adapter-caching fixes verified in local E2E testing.
- Changes: `apps/worker/modal_app.py`, `apps/worker/Dockerfile.cpu`, `render.yaml`, `.github/workflows/ci.yml`, `apps/worker/worker/{pipeline/ocr.py,pipeline/overlay.py,models/registry.py,tasks.py}`, `apps/api/{app/config.py,app/queue.py,pyproject.toml}`, `apps/web/package*.json`.
- Verification: local E2E passed on real invoices (`invoice_CPC000692500.pdf` with YOLOv8x, `invoice_CPI007528982.pdf` with LayoutLMv3); `pytest` (20/20), `ruff check`, `mypy --strict`, and `tsc --noEmit` all green.
- Open issues / next: create `invoice-worker-secrets` in Modal, run `modal deploy apps/worker/modal_app.py`, connect repo to Render & Vercel.

## 2026-12-29 — Switch production stack to $0/month (Render Free API + Modal CPU/GPU workers)
- Goal: eliminate paid Render Redis/worker/disk costs by routing all 4 models through Modal (`CpuInvoiceWorker` for YOLOv8x/LayoutLMv3, `GpuInvoiceWorker` for Gemma4/Qwen3-VL) behind Render Free `invoice-api`.
- Changes: `render.yaml` (free `invoice-api` only), `apps/worker/modal_app.py` (added `CpuInvoiceWorker` + `cpu_image`), `apps/api/app/queue.py`.
- Verification: `pytest`, `ruff`, and `mypy --strict` verified green before push.
- Open issues / next: refresh Render Blueprint (now $0/mo), run `modal deploy apps/worker/modal_app.py`, and set `NEXT_PUBLIC_API_URL` in Vercel.
