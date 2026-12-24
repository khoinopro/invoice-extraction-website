# Invoice Intelligence System — Planning Docs

Web app: user uploads an invoice PDF → 4 fine-tuned models extract key fields (name, value, bbox, confidence) → result is shown (like `demo_notebook/*.ipynb`) and stored in a database.

## Document index
| File | Purpose |
|---|---|
| [01-product-overview.md](01-product-overview.md) | Vision, users, scope, success metrics |
| [02-functional-requirements.md](02-functional-requirements.md) | Features & user stories |
| [03-nonfunctional-requirements.md](03-nonfunctional-requirements.md) | Performance, GPU cost, reliability, privacy |
| [04-tech-stack.md](04-tech-stack.md) | Chosen technologies and why |
| [05-architecture.md](05-architecture.md) | Components, pipeline, model serving, data flow |
| [06-domain-model.md](06-domain-model.md) | DB schema, JSON output schema, storage layout |
| [07-security-and-auth.md](07-security-and-auth.md) | Auth, RLS, upload safety, secrets |
| [08-infrastructure-and-devops.md](08-infrastructure-and-devops.md) | Environments, Docker, GPU hosting, CI/CD |
| [09-integrations.md](09-integrations.md) | Supabase/S3, OCR, export, webhooks |
| [10-build-plan-and-milestones.md](10-build-plan-and-milestones.md) | Phased roadmap |
| [11-acceptance-and-testing.md](11-acceptance-and-testing.md) | Test strategy, metrics, definition of done |
| [12-agent-harness.md](12-agent-harness.md) | AI-assisted workflow: context, tools, verification, observability, guardrails |

## Existing assets (in workspace)
| Model | Weights | Notebook | Type |
|---|---|---|---|
| Gemma4-E4B (LoRA, 4-bit, Unsloth) | `model weight/Gemma4/final_adapter_v1` | `demo_notebook/Gemma4.ipynb` | Vision-LLM, multi-pass JSON + bbox |
| Qwen3-VL (LoRA) | `model weight/Qwen3VL/final_adapter` | `demo_notebook/Qwen3VL.ipynb` | Vision-LLM |
| LayoutLMv3 | `model weight/LayoutLMv3/model.bin` | `demo_notebook/LayoutLMv3.ipynb` | OCR + token classification |
| YOLOv8x | `model weight/Yolov8x/best.pt` | `demo_notebook/Yolov8x.ipynb` | Field/region detector |
| YOLOv8s `router_v1.pt` | `model weight/Yolov8s/` | — | Not used (single invoice type, no routing needed) |

## Open questions (please confirm)
1. ~~Router~~ — decided: no router; only one invoice type is supported.
2. Should the UI let users choose one model, or run all 4 and compare/ensemble?
3. Supabase (Postgres + Storage, recommended) vs S3 + RDS?
4. Where will GPU inference run (own GPU box, RunPod/Modal, Kaggle only for demo)?
5. Does the training label schema equal the DocILE field list used in `Gemma4.ipynb` (`EXPECTED_FIELDS`)?
