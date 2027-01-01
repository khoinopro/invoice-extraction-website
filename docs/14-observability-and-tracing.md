# 14. Observability & Pipeline Tracing Plan

## 1. Goal
Give users and developers full visibility into **which step costs the most time** when uploading an invoice and waiting for extraction results across **Next.js (Vercel) → FastAPI (Render) → Worker (Modal CPU/GPU) → Supabase**, with **$0 extra hosting cost** and **no mandatory database migration**.

---

## 2. End-to-End Span Taxonomy

Every extraction job produces an ordered list of timing spans (`TraceSpan`) covering the full request lifecycle:

| # | Span `step` | Where measured | What it reveals |
|---|---|---|---|
| 1 | `api.upload_and_enqueue` | FastAPI (`POST /api/documents`) | Storage upload + DB insert + Modal webhook latency |
| 2 | `worker.queue_wait` | Worker (`started_at - job.created_at`) | Modal cold container boot + GPU scheduling wait |
| 3 | `worker.download_pdf` | Worker (`tasks.py`) | Supabase Storage download speed |
| 4 | `worker.render_pdf` | Worker (`pipeline/pdf.py`) | PyMuPDF PDF → PNG rendering time (scales with page count) |
| 5 | `worker.model_load` | Worker (`models/registry.py`) | `0 ms` on warm container vs ~5–15 s on cold start (`cold_start: true/false`) |
| 6 | `model.*` (sub-spans) | Model adapters | Per-model & per-page breakdown (see below) |
| 7 | `worker.postprocess` | Model adapters | Value normalization + FR-4.5 math/date validation |
| 8 | `worker.render_overlays` | Worker (`tasks.py`) | Per-page PIL overlay rendering + Supabase Storage upload |
| 9 | `worker.db_persist` | Worker (`tasks.py`) | PostgREST inserts (`pages`, `extraction_results`, `fields`, `line_items`, `jobs`, `documents`) |

### Per-Model Sub-Spans (`model.*`)
- **Gemma4-E4B & Qwen3-VL-8B:**
  - `model.p{n}.identity` — detail: `tokens`, `max_tokens`, `tok_per_s`
  - `model.p{n}.amounts` — detail: `tokens`, `max_tokens`, `tok_per_s`
  - `model.p{n}.tax_details` — detail: `tokens`, `max_tokens`, `tok_per_s`
  - `model.p{n}.line_items` — detail: `tokens`, `max_tokens`, `tok_per_s`
  - `model.p{n}.rapidocr_refine` — RapidOCR text extraction + bbox snapping
- **YOLOv8x (6-ch Chargrid):**
  - `model.p{n}.paddleocr` — PaddleOCR token extraction
  - `model.p{n}.chargrid_build` — 6-channel `(1664, 1280, 6)` tensor construction
  - `model.p{n}.yolo_infer` — Ultralytics forward pass + NMS
- **LayoutLMv3:**
  - `model.p{n}.paddleocr` — PaddleOCR token extraction
  - `model.p{n}.layoutlmv3_infer` — Sliding-window `512/128` forward pass
  - `model.p{n}.spatial_merge` — BIO decoding + spatial token merge

---

## 3. Data Model (Zero DB Migration)

Extend `ExtractionMeta` in `packages/schema/invoice_schema/models.py` and `packages/schema/ts/index.ts` with an optional `timings` list stored inside the existing `extraction_results.final_json`:

```json
{
  "meta": {
    "latency_ms": 194360,
    "pages": 1,
    "cold_start": true,
    "timings": [
      { "step": "worker.queue_wait", "duration_ms": 3200 },
      { "step": "worker.download_pdf", "duration_ms": 420 },
      { "step": "worker.render_pdf", "duration_ms": 180, "detail": { "pages": 1 } },
      { "step": "worker.model_load", "duration_ms": 6800, "detail": { "cold_start": true, "precision": "bf16" } },
      { "step": "model.p1.identity", "duration_ms": 64200, "detail": { "tokens": 644, "tok_per_s": 10.0 } },
      { "step": "model.p1.amounts", "duration_ms": 15800, "detail": { "tokens": 160, "tok_per_s": 10.1 } },
      { "step": "model.p1.tax_details", "duration_ms": 14900, "detail": { "tokens": 150, "tok_per_s": 10.1 } },
      { "step": "model.p1.line_items", "duration_ms": 81500, "detail": { "tokens": 820, "tok_per_s": 10.1 } },
      { "step": "model.p1.rapidocr_refine", "duration_ms": 1100 },
      { "step": "worker.render_overlays", "duration_ms": 950, "detail": { "pages": 1 } },
      { "step": "worker.db_persist", "duration_ms": 510 }
    ]
  }
}
```

- **Backward compatible:** `timings` defaults to `[]` and `cold_start` defaults to `None`, so all previously extracted documents continue to load cleanly.

---

## 4. Phased Implementation Plan

### Phase 1 — Built-in Timing Waterfall (In-App + Logs, Free)
1. **Schema (`packages/schema`):**
   - Add `TraceSpan(step: str, duration_ms: int, detail: dict[str, Any] = {})` to Python (`models.py`) and TypeScript (`ts/index.ts`).
   - Add `timings: list[TraceSpan] = []` and `cold_start: bool | None = None` to `ExtractionMeta`.
2. **Worker (`apps/worker`):**
   - Add `apps/worker/worker/pipeline/tracing.py` with a lightweight `SpanRecorder` context manager (`with trace.span("worker.download_pdf"): ...`).
   - Instrument `_execute_extraction_job` in `worker/tasks.py` and all 4 adapters (`gemma4.py`, `qwen3vl.py`, `yolov8x.py`, `layoutlmv3.py`).
   - Compute `worker.queue_wait` from `jobs.created_at` → `started_at`.
   - Emit one structured summary line in Modal Logs (`[trace] job=<id> model=<m> total=<ms>ms top=<step>`).
3. **Web UI (`apps/web`):**
   - Add a **`Trace`** tab in `apps/web/src/components/ResultPanel.tsx` beside `General Fields | Line Items | Raw JSON`.
   - Render a horizontal waterfall bar per span showing:
     - Step name & badge (`Cold start` / `Warm`)
     - Duration (`s` or `ms`) and `%` of total wall time
     - Extra metadata (`tokens`, `tok/s`, `precision`, `pages`) when present.

### Phase 2 — Live Stage Progress While Waiting (Optional)
- Add a lightweight `stage` text column on `public.jobs` (or update `jobs.error`/`jobs.stage` via a small migration `0003_job_stage.sql`).
- Worker patches `stage` at each milestone (`downloading` → `loading_model` → `pass 2/4 (amounts)` → `rendering_overlays` → `saving`).
- Frontend polling (`GET /api/jobs/{id}`) displays the live stage + elapsed seconds in the status banner so the user never wonders if a job is stuck.

### Phase 3 — OpenTelemetry (OTLP) Export (Optional, Production Scale)
- Add optional `OTEL_EXPORTER_OTLP_ENDPOINT` env var to API (`apps/api`) and Worker (`apps/worker`).
- Propagate W3C `traceparent` header from FastAPI → Modal webhook → Worker so a single trace ID links Vercel → Render → Modal → Supabase.
- Export spans to any free-tier OTLP backend (**Grafana Cloud Tempo**, **Axiom**, or **Honeycomb**) for p50/p95 latency dashboards and preemption alerts.

---

## 5. Acceptance Criteria (Phase 1)
- [ ] `TraceSpan` validated in both Pydantic v2 (`pytest`) and strict TypeScript (`tsc --noEmit`).
- [ ] Every extraction across all 4 models populates `meta.timings` with non-negative `duration_ms` spans.
- [ ] Warm vs cold container loads are clearly distinguished (`worker.model_load` = `0 ms` on warm hits).
- [ ] `ResultPanel` displays the **`Trace`** tab with percentage bars and gracefully hides/explains when older documents have no `timings`.
- [ ] Zero added latency overhead (< 1 ms total for `time.perf_counter()` recording).
