# 05 — Architecture

```mermaid
flowchart LR
  U[User Browser<br/>Next.js] -->|upload PDF| API[FastAPI]
  API -->|store PDF| ST[(Supabase Storage / S3)]
  API -->|create job| DB[(Supabase Postgres)]
  API -->|enqueue| Q[[Redis Queue]]
  Q --> W[GPU Worker]
  W -->|read PDF| ST
  W --> PRE[Pre-process: PDF→PNG, OCR]
  PRE --> RT{Model select}
  RT --> G[Gemma4 LoRA]
  RT --> Qw[Qwen3-VL LoRA]
  RT --> L[LayoutLMv3]
  RT --> Y[YOLOv8x + OCR]
  G & Qw & L & Y --> NORM[Normalizer → unified JSON]
  NORM -->|save result| DB
  NORM -->|overlays| ST
  U <-->|poll / realtime| API
```

## Pipeline per job
1. **Ingest** — validate PDF, save to storage, insert `documents` row (`queued`).
2. **Pre-process** — render pages; OCR runs per the chosen model: PaddleOCR (YOLOv8x, LayoutLMv3) or RapidOCR (Qwen3-VL, Gemma4).
3. **Select model** — user choice picks the model(s); no router (single invoice type).
4. **Inference (model adapters)** — each implements `predict(pages, ocr) -> RawResult`:
   - *Gemma4 / Qwen3VL*: compact multi-pass prompts (header, parties, amounts, items), JSON repair, sliding window, then OCR bbox refinement.
   - *LayoutLMv3*: OCR tokens → BIO labels → merge to fields.
   - *YOLOv8x*: detect field regions → OCR text inside each box → field value.
5. **Normalize** — map to unified schema, parse dates/amounts/currency, validate (e.g. base + tax ≈ total).
6. **Persist** — `extraction_results`, `fields`, `line_items`; overlay PNGs to storage; status `done`.
7. **Notify** — UI polling/Supabase Realtime, optional webhook.

## Code layout (proposed)
```
/apps/web            Next.js frontend
/apps/api            FastAPI (routes, auth, jobs)
/apps/worker         Celery worker + model adapters
  /models/{gemma4,qwen3vl,layoutlmv3,yolov8x}.py
  /pipeline/{pdf,ocr,normalize,bbox_refine,evaluate}.py
/packages/schema     Shared JSON schema (pydantic + TS types)
/model_weights       (gitignored / pulled from storage at deploy)
/demo_notebook       existing notebooks (reference)
/docs                these files
```

## Key design rules
- One `ModelAdapter` interface → models are plug-and-play.
- Models loaded lazily on the worker; only one VLM resident at a time.
- Weights are not baked into API image; downloaded from storage/HF at worker start.
- Raw model output is always stored for debugging and retraining.
