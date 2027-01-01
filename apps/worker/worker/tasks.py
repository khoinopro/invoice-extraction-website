from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import httpx
from invoice_schema import ModelName, to_docile

from worker.celery_app import celery_app
from worker.models.registry import get_cached_adapter
from worker.pipeline.overlay import render_overlay
from worker.pipeline.pdf import render_document
from worker.pipeline.tracing import SpanRecorder


def _supabase_headers(service_key: str, content_type: str = "application/json") -> dict[str, str]:
    headers: dict[str, str] = {
        "apikey": service_key,
        "Content-Type": content_type,
        "Prefer": "return=representation",
    }
    if not service_key.startswith("sb_"):
        headers["Authorization"] = f"Bearer {service_key}"
    return headers


def _execute_extraction_job(job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
    """Download PDF from Supabase Storage, run fine-tuned model adapter, persist results."""
    supabase_url = os.environ["SUPABASE_URL"].rstrip("/")
    service_key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    bucket = os.getenv("SUPABASE_STORAGE_BUCKET", "invoices")
    rest = f"{supabase_url}/rest/v1"
    headers = _supabase_headers(service_key)

    trace = SpanRecorder()
    t_job = time.perf_counter()
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    job_patch = httpx.patch(
        f"{rest}/jobs",
        headers=headers,
        params={"id": f"eq.{job_id}"},
        json={"status": "processing", "started_at": now_iso},
        timeout=15.0,
    )
    job_patch.raise_for_status()
    patched_rows = job_patch.json()
    if patched_rows and patched_rows[0].get("created_at"):
        try:
            created_dt = datetime.fromisoformat(
                str(patched_rows[0]["created_at"]).replace("Z", "+00:00")
            )
            if created_dt.tzinfo is None:
                created_dt = created_dt.replace(tzinfo=timezone.utc)
            queue_wait_ms = max(0, int((now_dt - created_dt).total_seconds() * 1000))
            trace.add("worker.queue_wait", queue_wait_ms)
        except ValueError:
            pass

    httpx.patch(
        f"{rest}/documents",
        headers=headers,
        params={"id": f"eq.{document_id}"},
        json={"status": "processing"},
        timeout=15.0,
    ).raise_for_status()

    def _set_stage(stage: str) -> None:
        try:
            httpx.patch(
                f"{rest}/jobs",
                headers=headers,
                params={"id": f"eq.{job_id}"},
                json={"stage": stage},
                timeout=10.0,
            )
        except httpx.HTTPError:
            pass

    try:
        _set_stage("downloading_pdf")
        with trace.span("worker.download_pdf"):
            doc_resp = httpx.get(
                f"{rest}/documents",
                headers=headers,
                params={"id": f"eq.{document_id}"},
                timeout=15.0,
            )
            doc_resp.raise_for_status()
            doc = doc_resp.json()[0]
            storage_path = str(doc["storage_path"])
            suffix = Path(storage_path).suffix or ".pdf"

            dl_headers: dict[str, str] = {"apikey": service_key}
            if not service_key.startswith("sb_"):
                dl_headers["Authorization"] = f"Bearer {service_key}"
            file_resp = httpx.get(
                f"{supabase_url}/storage/v1/object/{bucket}/{storage_path.lstrip('/')}",
                headers=dl_headers,
                timeout=30.0,
            )
            file_resp.raise_for_status()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            input_path = tmp_dir / f"input{suffix}"
            input_path.write_bytes(file_resp.content)
            _set_stage("rendering_pdf")
            with trace.span("worker.render_pdf") as render_meta:
                pages = render_document(input_path, tmp_dir / "pages", dpi=180)
                render_meta["pages"] = len(pages)

            model_lit = cast(ModelName, model_name)
            adapter = get_cached_adapter(model_lit)
            cold_start = getattr(adapter, "_model", None) is None
            _set_stage("loading_model" if cold_start else "warming_model")
            with trace.span("worker.model_load", cold_start=cold_start):
                adapter.load()

            result = adapter.predict(
                [p.image_path for p in pages],
                document_id=document_id,
                on_stage=_set_stage,
            )
            for span in result.meta.timings:
                trace.spans.append(span)

            overlay_path: str | None = None
            page_records: list[dict[str, Any]] = []
            _set_stage("rendering_overlays")
            with trace.span("worker.render_overlays", pages=len(pages)):
                if pages:
                    up_headers: dict[str, str] = {
                        "apikey": service_key,
                        "Content-Type": "image/png",
                        "x-upsert": "true",
                    }
                    if not service_key.startswith("sb_"):
                        up_headers["Authorization"] = f"Bearer {service_key}"

                    for page in pages:
                        local_overlay = render_overlay(
                            page.image_path,
                            result,
                            tmp_dir / f"overlay-{model_name}-page-{page.page_no}.png",
                            page_no=page.page_no,
                        )
                        remote_path = (
                            f"{doc['user_id']}/{document_id}/overlays/"
                            f"{model_name}-page-{page.page_no}.png"
                        )
                        httpx.post(
                            f"{supabase_url}/storage/v1/object/{bucket}/{remote_path}",
                            headers=up_headers,
                            content=local_overlay.read_bytes(),
                            timeout=30.0,
                        ).raise_for_status()
                        if page.page_no == 1:
                            overlay_path = remote_path
                        page_records.append(
                            {
                                "document_id": document_id,
                                "page_no": page.page_no,
                                "image_path": remote_path,
                                "width": page.width,
                                "height": page.height,
                            }
                        )

        result.meta.cold_start = cold_start
        result.meta.timings = list(trace.spans)

        _set_stage("saving_results")
        t_persist = time.perf_counter()
        if page_records:
            page_headers = dict(headers)
            page_headers["Prefer"] = "resolution=merge-duplicates,return=representation"
            httpx.post(
                f"{rest}/pages",
                headers=page_headers,
                params={"on_conflict": "document_id,page_no"},
                json=page_records,
                timeout=20.0,
            ).raise_for_status()

        res_resp = httpx.post(
            f"{rest}/extraction_results",
            headers=headers,
            json={
                "job_id": job_id,
                "raw_output": to_docile(result),
                "final_json": result.model_dump(mode="json"),
                "warnings": [w.model_dump(mode="json") for w in result.warnings],
                "overlay_path": overlay_path,
            },
            timeout=20.0,
        )
        res_resp.raise_for_status()
        result_id = str(res_resp.json()[0]["id"])

        if result.fields:
            httpx.post(
                f"{rest}/fields",
                headers=headers,
                json=[
                    {
                        "result_id": result_id,
                        "label": f.label,
                        "text": f.text,
                        "normalized_value": f.normalized_value,
                        "page_no": f.page,
                        "bbox": f.bbox,
                        "confidence": f.confidence,
                        "verified": False,
                    }
                    for f in result.fields
                ],
                timeout=20.0,
            ).raise_for_status()

        if result.line_items:
            httpx.post(
                f"{rest}/line_items",
                headers=headers,
                json=[
                    {
                        "result_id": result_id,
                        "row_no": item.row,
                        "page_no": item.page,
                        "item_code": item.item_code.text if item.item_code else None,
                        "item_description": (
                            item.item_description.text if item.item_description else None
                        ),
                        "item_quantity": item.item_quantity.text if item.item_quantity else None,
                        "item_uom": item.item_uom.text if item.item_uom else None,
                        "item_amount": item.item_amount.text if item.item_amount else None,
                        "item_amount_total": (
                            item.item_amount_total.text if item.item_amount_total else None
                        ),
                        "bbox": item.bbox,
                    }
                    for item in result.line_items
                ],
                timeout=20.0,
            ).raise_for_status()

        done_iso = datetime.now(timezone.utc).isoformat()
        _set_stage("done")
        httpx.patch(
            f"{rest}/jobs",
            headers=headers,
            params={"id": f"eq.{job_id}"},
            json={
                "status": "done",
                "finished_at": done_iso,
                "latency_ms": result.meta.latency_ms,
            },
            timeout=15.0,
        ).raise_for_status()
        httpx.patch(
            f"{rest}/documents",
            headers=headers,
            params={"id": f"eq.{document_id}"},
            json={"status": "done", "page_count": result.meta.pages},
            timeout=15.0,
        ).raise_for_status()
        trace.add("worker.db_persist", int((time.perf_counter() - t_persist) * 1000))
        total_ms = int((time.perf_counter() - t_job) * 1000)
        print(
            trace.format_summary(job_id=job_id, model=model_name, total_ms=total_ms),
            flush=True,
        )
        return {"job_id": job_id, "status": "done", "result_id": result_id}
    except Exception as exc:
        fail_iso = datetime.now(timezone.utc).isoformat()
        httpx.patch(
            f"{rest}/jobs",
            headers=headers,
            params={"id": f"eq.{job_id}"},
            json={"status": "failed", "error": str(exc), "finished_at": fail_iso},
            timeout=15.0,
        )
        httpx.patch(
            f"{rest}/documents",
            headers=headers,
            params={"id": f"eq.{document_id}"},
            json={"status": "failed"},
            timeout=15.0,
        )
        raise


@celery_app.task(name="worker.tasks.run_cpu_extraction", max_retries=2)
def run_cpu_extraction(job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
    return _execute_extraction_job(job_id, document_id, model_name)


@celery_app.task(name="worker.tasks.run_gpu_extraction", max_retries=2)
def run_gpu_extraction(job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
    return _execute_extraction_job(job_id, document_id, model_name)
