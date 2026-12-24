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

## Pre-M1 prerequisites (blockers found during audit)
1. Copy `label_config.json` (`label2id`) into `model weight/LayoutLMv3/` so `model.bin` can be loaded with the exact class mapping.
2. Vendor/add the 6-channel patched `ultralytics` package (from your YOLOv8x fine-tuning folder) into `apps/worker/vendor/ultralytics/` so `best.pt` can run 6-channel Chargrid+RGB inference.

## Suggested order of first tasks
1. Resolve the two pre-M1 prerequisites above.
2. Define pydantic + TS schema (`packages/schema`) for the 18+6 fields, unified JSON, and DocILE converter.
3. Convert `Yolov8x.ipynb` + `LayoutLMv3.ipynb` (CPU-testable locally) and `Gemma4.ipynb` + `Qwen3VL.ipynb` into `apps/worker/models/*.py`.
4. Build CLI (`python run.py invoice.pdf --model <name>`) and verify JSON + overlay image parity against `desired_output/`.
5. Then API + queue (M2) → Frontend MVP (M3).

## Risks
| Risk | Mitigation |
|---|---|
| VRAM too small for 4 models | Lazy load, one VLM at a time, 4-bit, OOM pixel-cap fallback `[640×960, 512×768, 384×640]`, queue |
| VLM slow / loops | Existing 4-pass compact prompts + `RepetitionStoppingCriteria` + JSON repair, timeouts |
| Standard `ultralytics` rejects 6-ch YOLOv8x | Vendor the 6-channel patched `ultralytics` in `worker-cpu` |
| Missing `label_config.json` breaks LayoutLMv3 | Add to pre-M1 checklist and bundle with `model.bin` in private storage |
| `adapter_config.json` has local ModelScope path (Gemma4) | Always pass explicit HF `BASE_MODEL_ID` when loading |
| Inconsistent outputs/bboxes between models | Normalizer + 0–1 bbox conversion + schema validation |
| Weights too large for git | Private bucket download at worker startup (gitignored) |
| Scanned/low-quality PDFs | Image preprocessing (deskew, denoise) |
