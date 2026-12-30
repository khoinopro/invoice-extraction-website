from __future__ import annotations

import csv
import io
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from invoice_schema import LINE_ITEM_FIELDS, ModelName, UnifiedExtractionResult
from pydantic import BaseModel

from app.auth import AuthenticatedUser, get_current_user
from app.db import InvoiceRepository, SupabaseRepository
from app.queue import CeleryDispatcher, JobDispatcher
from app.storage import StorageBackend, SupabaseStorageBackend

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB (FR-1.1)

MODEL_VERSIONS: dict[ModelName, str] = {
    "gemma4": "final_adapter_v1",
    "qwen3vl": "final_adapter",
    "layoutlmv3": "v1",
    "yolov8x": "best.pt",
}

router = APIRouter(prefix="/api", tags=["invoices"])


def get_storage() -> StorageBackend:
    return SupabaseStorageBackend()


def get_repo() -> InvoiceRepository:
    return SupabaseRepository()


def get_dispatcher() -> JobDispatcher:
    return CeleryDispatcher()


def _detect_file_type(data: bytes) -> tuple[str, str]:
    """Validate file magic bytes (FR-1.3): returns (extension, content_type)."""
    if data.startswith(b"%PDF-"):
        return ".pdf", "application/pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported or corrupt file. Upload a valid PDF, PNG, or JPEG.",
    )


class FieldPatchRequest(BaseModel):
    value: str | None = None
    verified: bool | None = None


@router.post("/documents", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile = File(...),  # noqa: B008
    model: ModelName = Form("yolov8x"),  # noqa: B008
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    storage: StorageBackend = Depends(get_storage),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
    dispatcher: JobDispatcher = Depends(get_dispatcher),  # noqa: B008
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")

    ext, content_type = _detect_file_type(raw)
    safe_name = (file.filename or f"invoice{ext}").replace("\\", "/").split("/")[-1]
    storage_key = f"{user.id}/{uuid.uuid4()}/original{ext}"
    storage.put_bytes(storage_key, raw, content_type)

    doc, job = repo.create_document_and_job(
        user_id=user.id,
        filename=safe_name,
        storage_path=storage_key,
        model=model,
        model_version=MODEL_VERSIONS[model],
    )
    dispatcher.enqueue(job_id=str(job["id"]), document_id=str(doc["id"]), model=model)
    return {
        "document_id": doc["id"],
        "job_id": job["id"],
        "model": model,
        "status": job["status"],
    }


@router.get("/documents")
def list_documents(
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
) -> dict[str, Any]:
    return {"documents": repo.list_documents(user_id=user.id)}


@router.delete("/documents/failed")
def delete_failed_documents(
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
    storage: StorageBackend = Depends(get_storage),  # noqa: B008
) -> dict[str, Any]:
    deleted = repo.delete_failed_documents(user_id=user.id)
    for doc in deleted:
        storage_path = doc.get("storage_path")
        if storage_path:
            try:
                storage.delete(str(storage_path))
            except Exception:
                pass
    return {"deleted": len(deleted)}


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
    storage: StorageBackend = Depends(get_storage),  # noqa: B008
) -> dict[str, Any]:
    deleted = repo.delete_document(document_id=document_id, user_id=user.id)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    storage_path = deleted.get("storage_path")
    if storage_path:
        try:
            storage.delete(str(storage_path))
        except Exception:
            pass
    return {"deleted": True, "document_id": document_id}


@router.get("/jobs/{job_id}")
def get_job_status(
    job_id: str,
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
) -> dict[str, Any]:
    job = repo.get_job(job_id=job_id, user_id=user.id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@router.get("/documents/{document_id}/result")
def get_document_result(
    document_id: str,
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
    storage: StorageBackend = Depends(get_storage),  # noqa: B008
) -> dict[str, Any]:
    doc = repo.get_document(document_id=document_id, user_id=user.id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    result_row = repo.get_latest_result(document_id=document_id, user_id=user.id)
    if result_row is None:
        raise HTTPException(status_code=404, detail="Extraction result not ready yet.")

    overlay_url = (
        storage.signed_url(str(result_row["overlay_path"]))
        if result_row.get("overlay_path")
        else None
    )
    page_rows = repo.list_pages(document_id=document_id, user_id=user.id)
    page_overlays = [
        {
            "page_no": int(p["page_no"]),
            "overlay_url": storage.signed_url(str(p["image_path"])),
        }
        for p in page_rows
        if p.get("image_path")
    ]
    return {
        "document_id": document_id,
        "filename": doc["filename"],
        "original_url": storage.signed_url(str(doc["storage_path"])),
        "overlay_url": overlay_url,
        "page_overlays": page_overlays,
        "result": result_row["final_json"],
        "warnings": result_row["warnings"],
        "field_rows": result_row.get("field_rows", []),
    }


@router.patch("/fields/{field_id}")
def patch_field(
    field_id: str,
    body: FieldPatchRequest,
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
) -> dict[str, Any]:
    updated = repo.update_field(
        field_id=field_id,
        user_id=user.id,
        new_value=body.value,
        verified=body.verified,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Field not found.")
    field_row, warnings = updated
    return {"field": field_row, "warnings": warnings}


@router.get("/documents/{document_id}/export")
def export_document(
    document_id: str,
    format: Literal["json", "csv"] = Query("json"),
    user: AuthenticatedUser = Depends(get_current_user),  # noqa: B008
    repo: InvoiceRepository = Depends(get_repo),  # noqa: B008
) -> Response:
    result_row = repo.get_latest_result(document_id=document_id, user_id=user.id)
    if result_row is None:
        raise HTTPException(status_code=404, detail="Extraction result not found.")

    unified = UnifiedExtractionResult.model_validate(result_row["final_json"])
    if format == "json":
        return Response(
            content=unified.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{document_id}.json"'},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "row", "label", "text", "normalized_value", "confidence", "page"])
    for f in unified.fields:
        writer.writerow(
            ["general", "", f.label, f.text, f.normalized_value or "", f.confidence or "", f.page]
        )
    for row in unified.line_items:
        for col in LINE_ITEM_FIELDS:
            cell = getattr(row, col)
            if cell is None:
                continue
            writer.writerow(
                [
                    "line_item",
                    row.row,
                    col,
                    cell.text,
                    cell.normalized_value or "",
                    cell.confidence or "",
                    row.page,
                ]
            )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{document_id}.csv"'},
    )
