# 13 — Deployment Guide (Phase 1 CPU → Phase 2 GPU)

Step-by-step runbook to deploy the **Invoice Intelligence System** with **YOLOv8x + LayoutLMv3** first (Phase 1), then plug in **Gemma4-E4B + Qwen3-VL-8B** later (Phase 2) with zero code changes.

---

## Architecture overview
- **DNS:** Cloudflare (`DNS-only` / grey cloud)
- **Frontend:** Vercel (`apps/web`, Next.js 15)
- **API + CPU Worker + Queue:** Render (`render.yaml` Blueprint: FastAPI Docker + CPU worker Docker + Redis)
- **DB / Storage / Auth:** Supabase (`https://ssqjtqztmkhmnnnpldfx.supabase.co`)
- **Model weights:** Private Hugging Face Hub repo (`Kldt2k4/invoice-extraction-weights`)
- **GPU Worker (Phase 2):** Modal (`apps/worker/modal_app.py`) or self-hosted GPU webhook

---

## Phase 1 — Go Live with YOLOv8x & LayoutLMv3

### 1. Pre-push checklist
- [ ] All CI checks green: `pytest`, `ruff check`, `mypy --strict`, `npm --prefix apps/web run typecheck && build`.
- [ ] `git push origin main` (triggers `.github/workflows/ci.yml`).

### 2. Supabase (already provisioned)
- [x] `supabase/migrations/0001_init.sql` (8 tables + RLS + private `invoices` bucket) applied.
- [x] `supabase/migrations/0002_grant_service_role.sql` (`service_role` table grants) applied.
- [ ] Once Vercel is live, open **Supabase → Authentication → URL Configuration** and set:
  - **Site URL:** `https://app.<yourdomain>`
  - **Redirect URLs:** `https://app.<yourdomain>/**`

### 3. Hugging Face (already uploaded)
- [x] Fine-tuned weights uploaded to `Kldt2k4/invoice-extraction-weights` (`Gemma4/`, `Qwen3VL/`, `LayoutLMv3/`, `Yolov8x/`).
- [ ] Create a **Read-only** token (`hf_...`) at https://huggingface.co/settings/tokens for Render and Modal (never use your Write token in production).

### 4. Render (API + CPU Worker + Redis)
1. In Render, click **New → Blueprint** and connect `khoinopro/invoice-extraction-website`.
2. Render reads [render.yaml](../render.yaml) and provisions:
   - `invoice-redis` (Redis queue)
   - `invoice-api` (FastAPI Docker web service, `/health`)
   - `invoice-worker-cpu` (Docker worker, 5 GB persistent disk at `/data/weights`, auto-downloads `Yolov8x/` + `LayoutLMv3/` on startup)
3. Set these environment variables in Render:

| Service | Key | Value |
|---|---|---|
| `invoice-api` | `SUPABASE_URL` | `https://ssqjtqztmkhmnnnpldfx.supabase.co` |
| `invoice-api` | `SUPABASE_ANON_KEY` | `sb_publishable_...` |
| `invoice-api` | `SUPABASE_SERVICE_ROLE_KEY` | `sb_secret_...` |
| `invoice-api` | `API_CORS_ORIGINS` | `https://app.<yourdomain>` |
| `invoice-api` | `GPU_WORKER_URL` | *(leave blank in Phase 1)* |
| `invoice-api` | `GPU_WORKER_SECRET` | *(leave blank in Phase 1)* |
| `invoice-worker-cpu` | `SUPABASE_URL` | `https://ssqjtqztmkhmnnnpldfx.supabase.co` |
| `invoice-worker-cpu` | `SUPABASE_SERVICE_ROLE_KEY` | `sb_secret_...` |
| `invoice-worker-cpu` | `HF_TOKEN` | Read-only `hf_...` token |

> **Cost note:** `invoice-worker-cpu` needs ~2–4 GB RAM for YOLOv8x + LayoutLMv3 + PaddleOCR (Render Standard plan). Free-tier Render web services have 512 MB RAM and sleep after 15 min idle.

### 5. Vercel (Next.js Frontend — Free)
1. In Vercel, click **Add New → Project** → import `khoinopro/invoice-extraction-website`.
2. Set **Root Directory** to `apps/web`.
3. Add these **3 public env vars** (never put `sb_secret_...` here!):

| Key | Value |
|---|---|
| `NEXT_PUBLIC_SUPABASE_URL` | `https://ssqjtqztmkhmnnnpldfx.supabase.co` |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | `sb_publishable_...` |
| `NEXT_PUBLIC_API_URL` | `https://api.<yourdomain>` *(or your Render API URL)* |

4. Click **Deploy**.

### 6. Cloudflare DNS (Free)
Add two CNAME records, both set to **DNS only (grey cloud)**:

| Type | Name | Target | Proxy |
|---|---|---|---|
| `CNAME` | `app` | `cname.vercel-dns.com` | **DNS only** |
| `CNAME` | `api` | `<your-render-api>.onrender.com` | **DNS only** |

Add `app.<yourdomain>` in Vercel (**Settings → Domains**) and `api.<yourdomain>` in Render (**Settings → Custom Domains**). Both platforms issue TLS certificates automatically.

### 7. Smoke test checklist
- [ ] `GET https://api.<yourdomain>/health` returns `{"status": "ok", ...}`.
- [ ] Open `https://app.<yourdomain>`, sign in, upload a sample invoice PDF with **YOLOv8x** and **LayoutLMv3**.
- [ ] Verify annotated overlay image, 18 general fields, 6-column line items, FR-4.5 warnings, inline field edit + `Save`, and JSON/CSV export.
- [ ] Verify User B cannot access User A's documents.

---

## Phase 2 — Plug in Gemma4-E4B & Qwen3-VL-8B (GPU)

Zero code changes required — just deploy the GPU worker and add 2 env vars in Render:

### Option A — Modal Serverless GPU (recommended, 24/7, scale-to-zero)
1. In Modal (**Secrets → + Create secret → Custom**), create **`invoice-worker-secrets`**:
   - `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_STORAGE_BUCKET=invoices`, `HF_TOKEN` (Read), `HF_WEIGHTS_REPO=Kldt2k4/invoice-extraction-weights`, `GPU_WORKER_SECRET=<random-secret>`.
2. Set `gpu="L4"` (24 GB VRAM) in [apps/worker/modal_app.py](../apps/worker/modal_app.py) and deploy:
   ```powershell
   .venv\Scripts\modal setup
   .venv\Scripts\modal deploy apps/worker/modal_app.py
   ```
3. Copy the printed `https://<user>--invoice-gpu-worker-extract-webhook.modal.run` URL and set `GPU_WORKER_URL` + `GPU_WORKER_SECRET` in Render's `invoice-api` service.

### Option B — Self-hosted GPU / Kaggle / RunPod
Run a GPU HTTP server wrapping `_execute_extraction_job` behind `X-Worker-Secret`, expose via Cloudflare Tunnel (`cloudflared`) or RunPod endpoint, and set `GPU_WORKER_URL` + `GPU_WORKER_SECRET` in Render.

---

## Local Development Reference
Run in two separate PowerShell terminals (with `LOCAL_INLINE_WORKER=true` in gitignored `.env`):
```powershell
# Terminal 1 — FastAPI (+ inline CPU worker for YOLOv8x & LayoutLMv3)
.venv\Scripts\uvicorn app.main:app --app-dir apps/api --reload --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js frontend
npm --prefix apps/web run dev
```
Open http://localhost:3000 (API docs: http://localhost:8000/docs).
