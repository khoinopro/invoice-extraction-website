# AGENTS.md — Project instructions for AI agents

Project: Invoice Intelligence System — upload invoice PDF → 4 fine-tuned models (Gemma4, Qwen3-VL, LayoutLMv3, YOLOv8x) → key fields + bbox → Supabase.

## Read first
- Spec: `docs/00-README.md` … `docs/11-acceptance-and-testing.md`; workflow: `docs/12-agent-harness.md`.
- Reference behavior: `demo_notebook/*.ipynb`.

## Decisions already made
- Single invoice type; **no router**.
- OCR: PaddleOCR for YOLOv8x + LayoutLMv3; RapidOCR for Qwen3-VL + Gemma4; **no Tesseract**.
- Hosting: Cloudflare DNS (DNS-only), Vercel (web), Render Docker (API + CPU worker), Modal/RunPod (GPU worker), Supabase (DB/Storage/Auth).
- All models return the unified JSON in `docs/06-domain-model.md`.

## Conventions
- Python 3.11, FastAPI, pydantic, ruff + mypy, pytest. TypeScript strict for web.
- Layout: `apps/web`, `apps/api`, `apps/worker`, `packages/schema`, `docs`, `scripts`.
- One commit per step; Conventional Commits with scope (`feat|fix|docs|test|chore(scope): summary`) plus a brief bulleted body describing what changed and why.

## Guardrails
- Never commit secrets, `.env`, `model weight/`, or real invoices.
- No destructive commands or force-push without asking the user.
- Ask before adding paid services or changing decisions above.

## Done means
Tests + lint pass, acceptance items in `docs/11` checked, `review.md` and `runs.csv` updated, changes committed.
