# 05 — Architecture

```mermaid
flowchart LR
  U[User Browser<br/>Next.js] -->|upload PDF| API[FastAPI]
  API -->|store PDF| ST[(Supabase Storage / S3)]
  API -->|create job| DB[(Supabase Postgres)]
  API -->|enqueue| Q[[Redis Queue]]
  Q -->|cpu queue| CPUW[Render CPU Worker]
  Q -->|gpu queue| GPUW[Modal/RunPod GPU Worker]
  CPUW & GPUW -->|read PDF| ST
  CPUW --> L[LayoutLMv3 + PaddleOCR]
  CPUW --> Y[YOLOv8x 6-ch Chargrid + PaddleOCR]
  GPUW --> G[Gemma4-E4B LoRA + RapidOCR]
  GPUW --> Qw[Qwen3-VL-8B LoRA + RapidOCR]
  G & Qw & L & Y --> NORM[Normalizer + Validator → unified JSON]
  NORM -->|save result| DB
  NORM -->|overlays| ST
  U <-->|poll / realtime| API
```

## Pipeline per job
1. **Ingest** — validate PDF, save to storage, insert `documents` row (`queued`).
2. **Pre-process** — render pages with PyMuPDF; run the OCR engine required by the chosen model: PaddleOCR (YOLOv8x, LayoutLMv3) or RapidOCR (Gemma4, Qwen3-VL).
3. **Select model** — user choice picks the model(s); no router (single invoice type).
4. **Inference (model adapters)** — each implements `predict(pages) -> RawResult` using the exact fine-tuned config:
   - **Gemma4-E4B LoRA** (`finetuning/gemma4-ft.py`, `demo_notebook/Gemma4.ipynb`):
     - Base `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit` (4-bit `FastVisionModel`), LoRA `r=16, alpha=16, dropout=0.1` (`peft 0.19.1`). Override local `base_model_name_or_path` from `adapter_config.json`; set `TORCHDYNAMO_DISABLE=1` if needed.
     - **4 compact passes**: `identity` (640 tok), `amounts` (320 tok), `tax_details` (384 tok), `line_items` (1400 tok). Greedy decode (`do_sample=False`), `repetition_penalty=1.12`, `RepetitionStoppingCriteria(window=48, repeats=3)`, OOM pixel-cap fallback `[640×960, 512×768, 384×640]`, JSON repair, drop missing-bbox entries.
     - Post-pass: **RapidOCR** snaps each extracted value to the best OCR line (`_bbox_model_raw` preserved, `_ocr_match_score` recorded as confidence proxy).
   - **Qwen3-VL-8B LoRA** (`finetuning/qwen3-ft.py`, `demo_notebook/Qwen3VL.ipynb`):
     - Base `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit` (4-bit `Qwen3VLForConditionalGeneration` + `BitsAndBytesConfig`, `qwen-vl-utils`), LoRA `r=16, alpha=16, dropout=0.1` (`peft 0.18.1`).
     - Same 4-pass compact inference, anti-loop, OOM pixel fallback, JSON repair, and RapidOCR bbox refinement as Gemma4.
   - **LayoutLMv3** (`finetuning/layoutlmv3-ft.ipynb`, `demo_notebook/LayoutLMv3.ipynb`, `evaluate/layoutlmv3-eval.py`):
     - Render PDF at 300 DPI → PaddleOCR tokens + `0–1000` normalized boxes → `LayoutLMv3Processor(apply_ocr=False)` with sliding window `max_length=512, stride=128`.
     - Load custom `ModelModule(num_labels)` (`microsoft/layoutlmv3-base` + `class_weights` buffer) from `model.bin` (`strict=False`) using `label_config.json`.
     - Aggregate first-subword softmax probabilities across overlapping windows (keep max prob per `word_id`), filter `!= "O"` and `prob > 0.25`.
     - Spatial token merge (`merge_spatial_tokens`): strip `B-`/`I-`, merge horizontally adjacent tokens on same line (`overlap_y > 0.3·min_h`, gap `≤ 60`), merge vertically **only** for `*address` fields; merged confidence = mean of token confidences.
   - **YOLOv8x** (`finetuning/yolov8x-ft.py`, `demo_notebook/Yolov8x.ipynb`, `evaluate/yolov8x-eval.py`):
     - Resize page to `1280×1664` (`LANCZOS4`) → PaddleOCR (`use_angle_cls=True, lang='en'`).
     - Build 3-channel **Chargrid** (107-char alphabet, base-5 3-digit RGB encoding scaled to `uint8`) and concatenate with RGB → **6-channel tensor `(1664, 1280, 6)`**.
     - Predict with **6-channel patched `ultralytics`** (`best.pt`, `imgsz=(1664, 1280)`, `conf=0.25`) → map PaddleOCR text inside each predicted box to `text`.
5. **Normalize & Validate** — map labels to the 18+6 canonical schema, normalize bbox to `0–1`, group line items by y-overlap, normalize dates/amounts (per `06-domain-model.md`), run FR-4.5 validation checks.
6. **Persist & Render** — save `extraction_results`, `fields`, `line_items`, `warnings`; render annotated overlay PNG (label + bbox + confidence, matching `desired_output/`) to storage; mark status `done`.
7. **Notify** — UI polling/Supabase Realtime, optional webhook.

## Code layout (proposed)
```
/apps/web            Next.js frontend
/apps/api            FastAPI (routes, auth, jobs)
/apps/worker         Celery/Modal workers + model adapters
  /models/{gemma4,qwen3vl,layoutlmv3,yolov8x}.py
  /models/chargrid.py          # 3-ch Chargrid encoder for YOLOv8x
  /models/layoutlmv3_module.py # custom ModelModule wrapper for model.bin
  /vendor/ultralytics          # 6-channel patched ultralytics for YOLOv8x
  /pipeline/{pdf,ocr,spatial_merge,normalize,validate,bbox_refine,overlay,evaluate}.py
/packages/schema     Shared JSON schema (pydantic + TS types)
/model weight        (gitignored / pulled from storage at deploy)
/demo_notebook       inference notebooks (reference)
/finetuning          training scripts & configs (reference)
/evaluate            evaluation scripts (reference)
/desired_output      target JSON + annotated image samples (reference)
/docs                these files
```

## Key design rules
- One `ModelAdapter` interface → models are plug-and-play.
- Keep the 4 fine-tuned VLM prompts unchanged at inference; apply formatting/vendor normalization in the shared normalizer.
- Models loaded lazily on the worker; only one VLM resident at a time on GPU.
- Weights are not baked into API image; downloaded from private storage / HF at worker start.
- Raw model output is always stored for debugging and retraining.
