# 03 — Non-Functional Requirements

| Area | Requirement |
|---|---|
| Performance | p95 ≤ 8 s/page for YOLO/LayoutLMv3; ≤ 30 s/page for Gemma4/Qwen3VL (4-bit, 1 GPU) |
| Throughput | Queue-based; 1 GPU worker handles ~2–4 pages/min for VLMs; scale by adding workers |
| GPU memory | Do not load all 4 models at once on a small GPU. Lazy-load, LRU-unload; VLM 4-bit ≈ 8–16 GB VRAM |
| Reliability | Retries (max 2) with idempotent jobs; fail-safe JSON repair (as in notebooks' anti-loop/repair logic) |
| Availability | 99% for API/UI; inference may degrade to "queued" |
| Scalability | Stateless API; workers pull from queue |
| Security/Privacy | Invoices contain PII/financial data: encryption at rest + in transit, per-user isolation, retention policy (default 90 days, deletable) |
| Observability | Structured logs, per-job timings, model version, error rate dashboard |
| Maintainability | Model adapters behind one interface; weights versioned (`final_adapter_v1`, …) |
| Accuracy | Tracked per field using the Step-7 evaluation code; regression gate in CI |
| Usability | Responsive UI, progress indicator, English UI (Vietnamese optional) |
| Cost | Auto-stop GPU when idle; cap pages per user/day |
