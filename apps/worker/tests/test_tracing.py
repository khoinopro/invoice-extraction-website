from __future__ import annotations

from invoice_schema import ExtractionMeta, TraceSpan

from worker.pipeline.tracing import SpanRecorder


def test_span_recorder_and_schema_roundtrip() -> None:
    rec = SpanRecorder()
    rec.add("worker.queue_wait", 1250)
    with rec.span("model.p1.identity", page=1) as meta:
        meta["tokens"] = 512
        meta["tok_per_s"] = 12.5

    assert len(rec.spans) == 2
    assert rec.spans[0] == TraceSpan(step="worker.queue_wait", duration_ms=1250, detail={})
    assert rec.spans[1].detail["tokens"] == 512
    assert rec.spans[1].detail["tok_per_s"] == 12.5

    ext_meta = ExtractionMeta(latency_ms=4200, pages=1, cold_start=True, timings=rec.spans)
    dumped = ext_meta.model_dump(mode="json")
    restored = ExtractionMeta.model_validate(dumped)
    assert restored.cold_start is True
    assert len(restored.timings) == 2

    summary = rec.format_summary(job_id="job-1", model="gemma4", total_ms=4200)
    assert "[trace] job=job-1 model=gemma4 total=4200ms" in summary
    assert "worker.queue_wait=1250ms" in summary
