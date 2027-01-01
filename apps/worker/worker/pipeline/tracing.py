from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from invoice_schema import TraceSpan


class SpanRecorder:
    """Lightweight wall-clock span recorder for end-to-end extraction tracing."""

    def __init__(self) -> None:
        self.spans: list[TraceSpan] = []

    def add(self, step: str, duration_ms: int, **detail: Any) -> TraceSpan:
        clean_detail = {k: v for k, v in detail.items() if v is not None}
        span = TraceSpan(step=step, duration_ms=max(0, int(duration_ms)), detail=clean_detail)
        self.spans.append(span)
        return span

    @contextmanager
    def span(self, step: str, **detail: Any) -> Iterator[dict[str, Any]]:
        meta: dict[str, Any] = dict(detail)
        t0 = time.perf_counter()
        try:
            yield meta
        finally:
            ms = int((time.perf_counter() - t0) * 1000)
            self.add(step, ms, **meta)

    def format_summary(self, *, job_id: str, model: str, total_ms: int) -> str:
        top = max(self.spans, key=lambda s: s.duration_ms) if self.spans else None
        top_str = f"{top.step}={top.duration_ms}ms" if top else "none"
        parts = " ".join(f"{s.step}={s.duration_ms}ms" for s in self.spans)
        return f"[trace] job={job_id} model={model} total={total_ms}ms top={top_str} | {parts}"
