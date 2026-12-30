from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import httpx
from invoice_schema import ModelName, UnifiedExtractionResult

from app.config import settings


class InvoiceRepository(ABC):
    """Persistence contract for documents, jobs, extraction results, fields, and corrections."""

    @abstractmethod
    def create_document_and_job(
        self,
        *,
        user_id: str,
        filename: str,
        storage_path: str,
        model: ModelName,
        model_version: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Insert a document and initial queued job row."""

    @abstractmethod
    def list_documents(self, *, user_id: str) -> list[dict[str, Any]]:
        """List documents belonging to user_id, newest first."""

    @abstractmethod
    def get_document(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        """Fetch a single document if owned by user_id."""

    @abstractmethod
    def get_job(self, *, job_id: str, user_id: str) -> dict[str, Any] | None:
        """Fetch a job if its parent document belongs to user_id."""

    @abstractmethod
    def save_extraction_result(
        self,
        *,
        job_id: str,
        document_id: str,
        result: UnifiedExtractionResult,
        raw_output: dict[str, Any],
        overlay_path: str | None = None,
    ) -> dict[str, Any]:
        """Persist extraction_results, fields, line_items, and mark job/document done."""

    @abstractmethod
    def get_latest_result(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        """Fetch latest extraction result + fields + line_items for an owned document."""

    @abstractmethod
    def update_field(
        self,
        *,
        field_id: str,
        user_id: str,
        new_value: str | None,
        verified: bool | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        """Update field value/verified flag, log correction, and re-run FR-4.5 validation."""

    @abstractmethod
    def delete_document(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        """Delete a single document owned by user_id and return the deleted row."""

    @abstractmethod
    def delete_failed_documents(self, *, user_id: str) -> list[dict[str, Any]]:
        """Delete all failed documents owned by user_id and return the deleted rows."""

    @abstractmethod
    def list_pages(self, *, document_id: str, user_id: str) -> list[dict[str, Any]]:
        """List rendered page overlay records for an owned document, ordered by page_no."""


class SupabaseRepository(InvoiceRepository):
    """PostgREST repository backed by Supabase Postgres (service-role key, owner-filtered)."""

    def __init__(
        self,
        *,
        supabase_url: str | None = None,
        service_role_key: str | None = None,
    ) -> None:
        self._rest = f"{(supabase_url or settings.supabase_url).rstrip('/')}/rest/v1"
        self._key = service_role_key or settings.supabase_service_role_key

    def _headers(self, prefer: str = "return=representation") -> dict[str, str]:
        headers: dict[str, str] = {
            "apikey": self._key,
            "Content-Type": "application/json",
            "Prefer": prefer,
        }
        if not self._key.startswith("sb_"):
            headers["Authorization"] = f"Bearer {self._key}"
        return headers

    def create_document_and_job(
        self,
        *,
        user_id: str,
        filename: str,
        storage_path: str,
        model: ModelName,
        model_version: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        doc_resp = httpx.post(
            f"{self._rest}/documents",
            headers=self._headers(),
            json={
                "user_id": user_id,
                "filename": filename,
                "storage_path": storage_path,
                "status": "queued",
            },
            timeout=15.0,
        )
        doc_resp.raise_for_status()
        doc: dict[str, Any] = doc_resp.json()[0]

        job_resp = httpx.post(
            f"{self._rest}/jobs",
            headers=self._headers(),
            json={
                "document_id": doc["id"],
                "model": model,
                "model_version": model_version,
                "status": "queued",
            },
            timeout=15.0,
        )
        job_resp.raise_for_status()
        job: dict[str, Any] = job_resp.json()[0]
        return doc, job

    def _is_stale(self, iso_ts: str | None, *, max_age_seconds: int = 1020) -> bool:
        if not iso_ts:
            return False
        try:
            dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        except ValueError:
            return False
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() > max_age_seconds

    def _fail_stale_document(self, doc_id: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            httpx.patch(
                f"{self._rest}/documents",
                headers=self._headers(),
                params={"id": f"eq.{doc_id}", "status": "in.(queued,processing)"},
                json={"status": "failed"},
                timeout=10.0,
            )
            httpx.patch(
                f"{self._rest}/jobs",
                headers=self._headers(),
                params={"document_id": f"eq.{doc_id}", "status": "in.(queued,processing)"},
                json={
                    "status": "failed",
                    "error": "Worker timed out or was preempted.",
                    "finished_at": now_iso,
                },
                timeout=10.0,
            )
        except httpx.HTTPError:
            pass

    def list_documents(self, *, user_id: str) -> list[dict[str, Any]]:
        resp = httpx.get(
            f"{self._rest}/documents",
            headers=self._headers(),
            params={"user_id": f"eq.{user_id}", "order": "created_at.desc"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        for row in rows:
            if row.get("status") in ("queued", "processing") and self._is_stale(
                row.get("created_at")
            ):
                self._fail_stale_document(str(row["id"]))
                row["status"] = "failed"
        return rows

    def get_document(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        resp = httpx.get(
            f"{self._rest}/documents",
            headers=self._headers(),
            params={"id": f"eq.{document_id}", "user_id": f"eq.{user_id}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        return rows[0] if rows else None

    def delete_document(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        resp = httpx.delete(
            f"{self._rest}/documents",
            headers=self._headers(),
            params={"id": f"eq.{document_id}", "user_id": f"eq.{user_id}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        return rows[0] if rows else None

    def delete_failed_documents(self, *, user_id: str) -> list[dict[str, Any]]:
        resp = httpx.delete(
            f"{self._rest}/documents",
            headers=self._headers(),
            params={"user_id": f"eq.{user_id}", "status": "eq.failed"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        return rows

    def list_pages(self, *, document_id: str, user_id: str) -> list[dict[str, Any]]:
        if self.get_document(document_id=document_id, user_id=user_id) is None:
            return []
        resp = httpx.get(
            f"{self._rest}/pages",
            headers=self._headers(),
            params={"document_id": f"eq.{document_id}", "order": "page_no.asc"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        return rows

    def get_job(self, *, job_id: str, user_id: str) -> dict[str, Any] | None:
        resp = httpx.get(
            f"{self._rest}/jobs",
            headers=self._headers(),
            params={"id": f"eq.{job_id}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        if not rows:
            return None
        job = rows[0]
        doc = self.get_document(document_id=str(job["document_id"]), user_id=user_id)
        if doc is None:
            return None
        if job.get("status") in ("queued", "processing") and self._is_stale(
            job.get("started_at") or job.get("created_at")
        ):
            self._fail_stale_document(str(job["document_id"]))
            job["status"] = "failed"
            job["error"] = "Worker timed out or was preempted."
        return job

    def save_extraction_result(
        self,
        *,
        job_id: str,
        document_id: str,
        result: UnifiedExtractionResult,
        raw_output: dict[str, Any],
        overlay_path: str | None = None,
    ) -> dict[str, Any]:
        res_resp = httpx.post(
            f"{self._rest}/extraction_results",
            headers=self._headers(),
            json={
                "job_id": job_id,
                "raw_output": raw_output,
                "final_json": result.model_dump(mode="json"),
                "warnings": [w.model_dump(mode="json") for w in result.warnings],
                "overlay_path": overlay_path,
            },
            timeout=20.0,
        )
        res_resp.raise_for_status()
        row: dict[str, Any] = res_resp.json()[0]
        result_id = str(row["id"])

        if result.fields:
            field_payload = [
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
            ]
            f_resp = httpx.post(
                f"{self._rest}/fields",
                headers=self._headers(),
                json=field_payload,
                timeout=20.0,
            )
            f_resp.raise_for_status()

        if result.line_items:
            li_payload = [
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
            ]
            li_resp = httpx.post(
                f"{self._rest}/line_items",
                headers=self._headers(),
                json=li_payload,
                timeout=20.0,
            )
            li_resp.raise_for_status()

        now_iso = datetime.now(timezone.utc).isoformat()
        httpx.patch(
            f"{self._rest}/jobs",
            headers=self._headers(),
            params={"id": f"eq.{job_id}"},
            json={
                "status": "done",
                "finished_at": now_iso,
                "latency_ms": result.meta.latency_ms,
            },
            timeout=15.0,
        ).raise_for_status()
        httpx.patch(
            f"{self._rest}/documents",
            headers=self._headers(),
            params={"id": f"eq.{document_id}"},
            json={"status": "done", "page_count": result.meta.pages},
            timeout=15.0,
        ).raise_for_status()
        return row

    def get_latest_result(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        doc = self.get_document(document_id=document_id, user_id=user_id)
        if doc is None:
            return None
        jobs_resp = httpx.get(
            f"{self._rest}/jobs",
            headers=self._headers(),
            params={"document_id": f"eq.{document_id}", "order": "created_at.desc", "limit": "1"},
            timeout=15.0,
        )
        jobs_resp.raise_for_status()
        jobs: list[dict[str, Any]] = jobs_resp.json()
        if not jobs:
            return None
        res_resp = httpx.get(
            f"{self._rest}/extraction_results",
            headers=self._headers(),
            params={"job_id": f"eq.{jobs[0]['id']}"},
            timeout=15.0,
        )
        res_resp.raise_for_status()
        results: list[dict[str, Any]] = res_resp.json()
        if not results:
            return None
        result_row = results[0]
        fields_resp = httpx.get(
            f"{self._rest}/fields",
            headers=self._headers(),
            params={"result_id": f"eq.{result_row['id']}"},
            timeout=15.0,
        )
        fields_resp.raise_for_status()
        result_row["field_rows"] = fields_resp.json()
        return result_row

    def update_field(
        self,
        *,
        field_id: str,
        user_id: str,
        new_value: str | None,
        verified: bool | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        from invoice_schema import validate_extraction

        f_resp = httpx.get(
            f"{self._rest}/fields",
            headers=self._headers(),
            params={"id": f"eq.{field_id}"},
            timeout=15.0,
        )
        f_resp.raise_for_status()
        f_rows: list[dict[str, Any]] = f_resp.json()
        if not f_rows:
            return None
        field_row = f_rows[0]

        res_resp = httpx.get(
            f"{self._rest}/extraction_results",
            headers=self._headers(),
            params={"id": f"eq.{field_row['result_id']}"},
            timeout=15.0,
        )
        res_resp.raise_for_status()
        res_row: dict[str, Any] = res_resp.json()[0]
        if self.get_job(job_id=str(res_row["job_id"]), user_id=user_id) is None:
            return None

        patch_body: dict[str, Any] = {}
        if new_value is not None:
            patch_body["text"] = new_value
            patch_body["normalized_value"] = new_value
        if verified is not None:
            patch_body["verified"] = verified

        upd_resp = httpx.patch(
            f"{self._rest}/fields",
            headers=self._headers(),
            params={"id": f"eq.{field_id}"},
            json=patch_body,
            timeout=15.0,
        )
        upd_resp.raise_for_status()
        updated_field: dict[str, Any] = upd_resp.json()[0]

        if new_value is not None:
            httpx.post(
                f"{self._rest}/corrections",
                headers=self._headers(),
                json={
                    "field_id": field_id,
                    "old_value": field_row.get("text"),
                    "new_value": new_value,
                    "user_id": user_id,
                },
                timeout=15.0,
            ).raise_for_status()

        unified = UnifiedExtractionResult.model_validate(res_row["final_json"])
        if new_value is not None:
            for item in unified.fields:
                if item.label == field_row["label"]:
                    item.text = new_value
                    item.normalized_value = new_value
        warnings = [w.model_dump(mode="json") for w in validate_extraction(unified)]
        unified.warnings = validate_extraction(unified)

        httpx.patch(
            f"{self._rest}/extraction_results",
            headers=self._headers(),
            params={"id": f"eq.{res_row['id']}"},
            json={"final_json": unified.model_dump(mode="json"), "warnings": warnings},
            timeout=15.0,
        ).raise_for_status()
        return updated_field, warnings


class InMemoryRepository(InvoiceRepository):
    """Deterministic in-memory repository for fast unit & integration tests."""

    def __init__(self) -> None:
        self.documents: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.results: dict[str, dict[str, Any]] = {}
        self.fields: dict[str, dict[str, Any]] = {}
        self.corrections: list[dict[str, Any]] = []

    def create_document_and_job(
        self,
        *,
        user_id: str,
        filename: str,
        storage_path: str,
        model: ModelName,
        model_version: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        doc_id = str(uuid.uuid4())
        doc = {
            "id": doc_id,
            "user_id": user_id,
            "filename": filename,
            "storage_path": storage_path,
            "page_count": 1,
            "status": "queued",
            "created_at": now,
        }
        job_id = str(uuid.uuid4())
        job = {
            "id": job_id,
            "document_id": doc_id,
            "model": model,
            "model_version": model_version,
            "status": "queued",
            "error": None,
            "latency_ms": None,
            "created_at": now,
        }
        self.documents[doc_id] = doc
        self.jobs[job_id] = job
        return doc, job

    def list_documents(self, *, user_id: str) -> list[dict[str, Any]]:
        return [d for d in self.documents.values() if d["user_id"] == user_id]

    def get_document(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        doc = self.documents.get(document_id)
        if doc is None or doc["user_id"] != user_id:
            return None
        return doc

    def get_job(self, *, job_id: str, user_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        if self.get_document(document_id=str(job["document_id"]), user_id=user_id) is None:
            return None
        return job

    def save_extraction_result(
        self,
        *,
        job_id: str,
        document_id: str,
        result: UnifiedExtractionResult,
        raw_output: dict[str, Any],
        overlay_path: str | None = None,
    ) -> dict[str, Any]:
        result_id = str(uuid.uuid4())
        field_rows: list[dict[str, Any]] = []
        for f in result.fields:
            fid = str(uuid.uuid4())
            frow = {
                "id": fid,
                "result_id": result_id,
                "label": f.label,
                "text": f.text,
                "normalized_value": f.normalized_value,
                "page_no": f.page,
                "bbox": f.bbox,
                "confidence": f.confidence,
                "verified": False,
            }
            self.fields[fid] = frow
            field_rows.append(frow)

        row = {
            "id": result_id,
            "job_id": job_id,
            "raw_output": raw_output,
            "final_json": result.model_dump(mode="json"),
            "warnings": [w.model_dump(mode="json") for w in result.warnings],
            "overlay_path": overlay_path,
            "field_rows": field_rows,
        }
        self.results[result_id] = row
        self.jobs[job_id]["status"] = "done"
        self.jobs[job_id]["latency_ms"] = result.meta.latency_ms
        self.documents[document_id]["status"] = "done"
        self.documents[document_id]["page_count"] = result.meta.pages
        return row

    def get_latest_result(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        if self.get_document(document_id=document_id, user_id=user_id) is None:
            return None
        doc_jobs = [j for j in self.jobs.values() if j["document_id"] == document_id]
        if not doc_jobs:
            return None
        job_id = doc_jobs[-1]["id"]
        for r in self.results.values():
            if r["job_id"] == job_id:
                return r
        return None

    def update_field(
        self,
        *,
        field_id: str,
        user_id: str,
        new_value: str | None,
        verified: bool | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        from invoice_schema import validate_extraction

        frow = self.fields.get(field_id)
        if frow is None:
            return None
        res_row = self.results[str(frow["result_id"])]
        if self.get_job(job_id=str(res_row["job_id"]), user_id=user_id) is None:
            return None

        if new_value is not None:
            self.corrections.append(
                {
                    "field_id": field_id,
                    "old_value": frow["text"],
                    "new_value": new_value,
                    "user_id": user_id,
                }
            )
            frow["text"] = new_value
            frow["normalized_value"] = new_value
        if verified is not None:
            frow["verified"] = verified

        unified = UnifiedExtractionResult.model_validate(res_row["final_json"])
        if new_value is not None:
            for item in unified.fields:
                if item.label == frow["label"]:
                    item.text = new_value
                    item.normalized_value = new_value
        new_warnings = validate_extraction(unified)
        unified.warnings = new_warnings
        warnings_json = [w.model_dump(mode="json") for w in new_warnings]
        res_row["final_json"] = unified.model_dump(mode="json")
        res_row["warnings"] = warnings_json
        return frow, warnings_json

    def delete_document(self, *, document_id: str, user_id: str) -> dict[str, Any] | None:
        doc = self.documents.get(document_id)
        if doc is None or doc["user_id"] != user_id:
            return None
        return self.documents.pop(document_id)

    def delete_failed_documents(self, *, user_id: str) -> list[dict[str, Any]]:
        to_delete = [
            doc_id
            for doc_id, doc in self.documents.items()
            if doc["user_id"] == user_id and doc["status"] == "failed"
        ]
        return [self.documents.pop(doc_id) for doc_id in to_delete]

    def list_pages(self, *, document_id: str, user_id: str) -> list[dict[str, Any]]:
        if self.get_document(document_id=document_id, user_id=user_id) is None:
            return []
        return []
