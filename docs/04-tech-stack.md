# 04 — Tech Stack

| Layer | Choice | Reason |
|---|---|---|
| Frontend | Next.js (React, TypeScript), Tailwind, `react-pdf`, canvas/SVG overlay | Upload UI + bbox viewer |
| Backend API | FastAPI (Python) | Same language as models; async; OpenAPI docs |
| Job queue | Redis + Celery (or ARQ / Supabase queue for MVP) | Async GPU jobs |
| Inference workers | PyTorch, Transformers, Unsloth (Gemma4/Qwen3VL LoRA), Ultralytics (YOLO), LayoutLMv3 (HF) | Matches notebooks |
| VLM serving (later) | vLLM or keep Unsloth in-process | Throughput |
| PDF render | PyMuPDF | PDF → page images |
| OCR (per model) | **PaddleOCR** for YOLOv8x and LayoutLMv3; **RapidOCR** for Qwen3-VL and Gemma4 (no Tesseract) | Matches the notebooks; VLMs use OCR for bbox refinement |
| Database | **Supabase Postgres** (JSONB for results) | Auth + RLS + storage in one |
| File storage | **Supabase Storage** (S3-compatible) — swap to AWS S3 via same interface | PDFs, page PNGs, overlays |
| Auth | Supabase Auth (JWT) | Row-level security |
| Containers | Docker, docker-compose | Local parity |
| CI/CD | GitHub Actions | Lint, test, build, deploy |
| Hosting | Frontend: Vercel · API: Render/Fly/VM · GPU worker: RunPod/Modal/own GPU server | GPU separation |

## Decision: Supabase vs S3
- **MVP → Supabase** (DB + storage + auth, free tier, fastest).
- **Scale/enterprise → S3 + RDS/Postgres** behind a `StorageBackend` interface so migration is config-only.
