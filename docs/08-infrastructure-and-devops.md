# 08 — Infrastructure & DevOps

## Deployment topology
```mermaid
flowchart LR
  DNS[Cloudflare DNS] --> WEB["Vercel: Next.js<br/>app.example.com"]
  DNS --> API["Render: FastAPI (Docker)<br/>api.example.com"]
  WEB -->|REST + JWT| API
  WEB -->|signed upload URL| ST[(Supabase Storage)]
  API --> DB[(Supabase Postgres)]
  API --> KV[[Render Key Value / Redis]]
  KV --> CPUW["Render background worker (Docker, CPU)<br/>YOLOv8x + PaddleOCR, LayoutLMv3 + PaddleOCR"]
  KV --> GPUW["GPU worker (Modal / RunPod)<br/>Gemma4, Qwen3-VL + RapidOCR"]
  CPUW --> DB
  GPUW --> DB
  CPUW --> ST
  GPUW --> ST
```

| Component | Host | Notes |
|---|---|---|
| DNS | Cloudflare | `app.` → Vercel, `api.` → Render |
| Frontend | Vercel | Next.js; never proxies PDF uploads (see limits below) |
| API | Render web service (Docker) | FastAPI; paid instance (free tier sleeps after ~15 min idle) |
| Queue | Render Key Value (Redis-compatible) | Celery/ARQ broker |
| CPU worker | Render background worker (Docker) | YOLOv8x, LayoutLMv3, PaddleOCR; needs ≥ 4 GB RAM (Pro plan) |
| GPU worker | Modal (recommended) or RunPod | Gemma4 and Qwen3-VL (bitsandbytes 4-bit requires CUDA) |
| DB / Storage / Auth | Supabase | see 06, 07 |

## Is this setup OK? (review)
- ✅ **Cloudflare + Vercel + Render + Supabase** is a standard, compatible stack.
- ⚠️ **Render has no GPU instances.** It can run YOLOv8x and LayoutLMv3 on CPU (slower, a few s/page), but **Gemma4 and Qwen3-VL cannot run on Render** at usable speed (bnb 4-bit needs CUDA). They need a GPU host → Modal (scale-to-zero, pay per second) or RunPod.
- ⚠️ **Vercel function request body limit is 4.5 MB** → upload PDFs from the browser directly to Supabase Storage (signed upload URL) or directly to `api.` on Render, not through Next.js API routes.
- ⚠️ **Cloudflare proxy (orange cloud)**: Vercel recommends DNS-only records; for Render also use DNS-only (or SSL mode "Full (strict)" if proxied). Proxy also caps requests at 100 s and 100 MB (free plan) — fine because jobs are async.
- ⚠️ **Render free tier** sleeps and has no background workers → use paid instances for API and worker.
- ⚠️ **Large images**: CPU worker image with torch + paddle is several GB; keep weights out of the image and cache them on a Render persistent disk.

## Environments
| Env | Purpose | Notes |
|---|---|---|
| local | dev | docker-compose: web, api, redis, cpu-worker, (gpu-worker if local GPU), Supabase CLI local |
| staging | QA | Vercel preview + Render staging services + Supabase staging + Modal staging app |
| prod | users | Vercel prod, Render prod, Supabase prod, Modal prod |

## Containers
- `api` (python-slim, FastAPI) → Render web service.
- `worker-cpu` (python + torch CPU, **6-channel patched `ultralytics`**, opencv, transformers, `paddleocr`) → Render background worker.
- `worker-gpu` (CUDA base + torch, `unsloth`, `peft 0.18–0.19`, `bitsandbytes`, `qwen-vl-utils`, `transformers`, `rapidocr-onnxruntime`) → Modal/RunPod.
- PaddleOCR and RapidOCR live in different images, avoiding dependency conflicts.
- Images exclude weights; workers pull them at startup into a disk/volume cache.

## Job routing between workers
- Queue `cpu` ← jobs with model `yolov8x` / `layoutlmv3` (Render worker).
- Queue `gpu` ← jobs with model `gemma4` / `qwen3vl` (Modal worker consumes from Redis, or API calls a Modal web endpoint and Modal writes the result to Supabase).

## Model weight management
- Store weights in a private bucket `models/{name}/{version}/`; record versions in a `model_registry` table:
  - `models/gemma4/final_adapter_v1/` (~165 MB LoRA + tokenizer/processor configs; override local `base_model_name_or_path` at load)
  - `models/qwen3vl/final_adapter/` (~205 MB LoRA + tokenizer/processor configs)
  - `models/layoutlmv3/v1/` (`model.bin` ~504 MB + **`label_config.json`**)
  - `models/yolov8x/v1/` (`best.pt` ~137 MB, 6-channel Chargrid+RGB)
- Large files (`model.bin` 504 MB, `adapter_model.safetensors` 165–205 MB, `best.pt` 137 MB) → never in git.

## CI/CD (GitHub Actions)
1. Lint + type-check (ruff, mypy, eslint, tsc).
2. Unit tests; integration test with a sample invoice on a mock adapter.
3. Build Docker images.
4. Deploy: web → Vercel (Git integration), api/worker-cpu → Render (auto-deploy from `main` or deploy hook), worker-gpu → `modal deploy`; run Supabase migrations.

## Monitoring
- Sentry (errors), Render/Vercel logs, Modal dashboard (GPU usage), queue-depth alert.
- Backups: Supabase PITR; storage lifecycle rules.
