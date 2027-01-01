# Invoice Intelligence System — Planning Docs

Web app: user uploads an invoice PDF → 4 fine-tuned models extract key fields (name, value, bbox, confidence) → result is shown (key-value JSON + annotated image with label, bbox & confidence, matching `desired_output/`) and stored in Supabase.

## Document index
| File | Purpose |
|---|---|
| [01-product-overview.md](01-product-overview.md) | Vision, users, scope, success metrics |
| [02-functional-requirements.md](02-functional-requirements.md) | Features, user stories, validation rules |
| [03-nonfunctional-requirements.md](03-nonfunctional-requirements.md) | Performance, GPU cost, reliability, privacy |
| [04-tech-stack.md](04-tech-stack.md) | Chosen technologies, model libs, hosting |
| [05-architecture.md](05-architecture.md) | Pipeline, per-model inference configs, code layout |
| [06-domain-model.md](06-domain-model.md) | DB schema, 18+6 fields, unified JSON, bbox & confidence rules |
| [07-security-and-auth.md](07-security-and-auth.md) | Auth, RLS, upload safety, secrets |
| [08-infrastructure-and-devops.md](08-infrastructure-and-devops.md) | Cloudflare/Vercel/Render/Modal topology, Docker, CI/CD |
| [09-integrations.md](09-integrations.md) | Supabase/S3, PaddleOCR/RapidOCR, HF base models, API |
| [10-build-plan-and-milestones.md](10-build-plan-and-milestones.md) | Phased roadmap, pre-M1 blockers, risks |
| [11-acceptance-and-testing.md](11-acceptance-and-testing.md) | Test strategy, confidence & IoU evaluation, definition of done |
| [12-agent-harness.md](12-agent-harness.md) | AI-assisted workflow: context, tools, verification, observability, guardrails |
| [13-deployment-guide.md](13-deployment-guide.md) | Step-by-step deployment runbook (Phase 1 CPU on Render/Vercel/Cloudflare → Phase 2 GPU on Modal) |
| [14-observability-and-tracing.md](14-observability-and-tracing.md) | End-to-end pipeline tracing plan (built-in timing waterfall, live stages, optional OpenTelemetry) |
| [15-vlm-inference-optimization.md](15-vlm-inference-optimization.md) | Merge-once LoRA + vLLM with Automatic Prefix Caching plan for 8–10× faster VLM inference |

## Reference folders (in workspace)
| Folder | Role |
|---|---|
| `demo_notebook/` | Inference reference for all 4 models (`Gemma4.ipynb`, `Qwen3VL.ipynb`, `LayoutLMv3.ipynb`, `Yolov8x.ipynb`) |
| `desired_output/` | Target deliverables per model: `key-value json/` + `image + label boundary + conf score/` |
| `finetuning/` | Training configs & custom model wrappers (`gemma4-ft.py`, `qwen3-ft.py`, `layoutlmv3-ft.ipynb`, `yolov8x-ft.py`) |
| `evaluate/` | Evaluation & spatial-merging scripts (`layoutlmv3-eval.py`, `yolov8x-eval.py`; VLM eval is in Step 7 of VLM notebooks) |
| `model weight/` | Fine-tuned checkpoints (gitignored; uploaded to private storage at deploy) |

## Existing model assets
| Model | Weights | Base / Architecture | OCR | Special requirements |
|---|---|---|---|---|
| **Gemma4-E4B** | `model weight/Gemma4/final_adapter_v1` (~165 MB LoRA) | `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit` (`r=16, alpha=16, peft 0.19.1`) | RapidOCR (bbox refine) | 4-pass compact prompts; override local `base_model_name_or_path` in `adapter_config.json`; CUDA 4-bit |
| **Qwen3-VL-8B** | `model weight/Qwen3VL/final_adapter` (~205 MB LoRA) | `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit` (`r=16, alpha=16, peft 0.18.1`) | RapidOCR (bbox refine) | 4-pass compact prompts; `qwen-vl-utils`; CUDA 4-bit |
| **LayoutLMv3** | `model weight/LayoutLMv3/model.bin` (~504 MB) + `label_config.json` (49 BIO classes) | `microsoft/layoutlmv3-base` wrapped in custom `ModelModule` | PaddleOCR (tokens + 0–1000 boxes) | Sliding window `512/128`; spatial token merge |
| **YOLOv8x** | `model weight/Yolov8x/best.pt` (~137 MB, 54 classes) | 6-channel YOLOv8x (`1664×1280`, Chargrid + RGB) | PaddleOCR (Chargrid + box text) | Uses vendored 6-channel `apps/worker/vendor/ultralytics/` |
| YOLOv8s `router_v1.pt` | `model weight/Yolov8s/` (~22.5 MB) | — | — | Not used (single invoice type, no router) |

## Decisions locked & remaining open items
- ✅ **No router** — single invoice type; user selects model(s).
- ✅ **OCR** — PaddleOCR for YOLOv8x & LayoutLMv3; RapidOCR for Gemma4 & Qwen3-VL; no Tesseract.
- ✅ **Canonical fields** — 18 general fields + 6 line-item fields (see `06-domain-model.md`).
- ✅ **Hosting** — Cloudflare DNS (DNS-only), Vercel (web), Render Docker (API + CPU worker + Redis), Modal/RunPod (GPU worker), Supabase (DB/Storage/Auth).
- ✅ **Pre-M1 prerequisites resolved** — `model weight/LayoutLMv3/label_config.json` (49 BIO classes) verified; 6-channel patched `ultralytics` vendored at `apps/worker/vendor/ultralytics/`.
- ❓ **Confirm before M5** — Should MVP UI select one model per upload and add side-by-side "Compare all 4" in M5, or do you want Compare in MVP?
