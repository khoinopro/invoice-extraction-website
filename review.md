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
