from __future__ import annotations

from fastapi.testclient import TestClient
from invoice_schema import (
    ExtractionMeta,
    FieldExtraction,
    LineItemCell,
    LineItemRow,
    UnifiedExtractionResult,
    validate_extraction,
)

from app.auth import AuthenticatedUser, get_current_user
from app.db import InMemoryRepository
from app.main import app
from app.queue import FakeDispatcher
from app.routes import get_dispatcher, get_repo, get_storage
from app.storage import InMemoryStorageBackend


def _make_client(
    user_id: str,
    repo: InMemoryRepository,
    storage: InMemoryStorageBackend,
    dispatcher: FakeDispatcher,
) -> TestClient:
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        id=user_id, email=f"{user_id}@example.com"
    )
    app.dependency_overrides[get_repo] = lambda: repo
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    return TestClient(app)


def test_upload_rejects_invalid_magic_bytes() -> None:
    repo = InMemoryRepository()
    storage = InMemoryStorageBackend()
    dispatcher = FakeDispatcher()
    client = _make_client("user-a", repo, storage, dispatcher)
    try:
        resp = client.post(
            "/api/documents",
            files={"file": ("fake.pdf", b"not-a-real-pdf", "application/pdf")},
            data={"model": "yolov8x"},
        )
        assert resp.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_full_upload_result_edit_export_and_rls_isolation() -> None:
    repo = InMemoryRepository()
    storage = InMemoryStorageBackend()
    dispatcher = FakeDispatcher()
    client_a = _make_client("user-a", repo, storage, dispatcher)
    try:
        # 1. Upload valid PDF
        up = client_a.post(
            "/api/documents",
            files={"file": ("invoice.pdf", b"%PDF-1.7\nfake-body", "application/pdf")},
            data={"model": "yolov8x"},
        )
        assert up.status_code == 202
        payload = up.json()
        doc_id = payload["document_id"]
        job_id = payload["job_id"]
        assert dispatcher.enqueued == [(job_id, doc_id, "yolov8x")]

        # 2. Job status visible to owner
        job_resp = client_a.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "queued"

        # 3. Simulate worker saving an inconsistent extraction (triggers FR-4.5 warning)
        res = UnifiedExtractionResult(
            document_id=doc_id,
            model="yolov8x",
            model_version="best.pt",
            fields=[
                FieldExtraction(label="document_id", text="INV-100", confidence=0.98),
                FieldExtraction(label="date_issue", text="05/31/2025", confidence=0.95),
                FieldExtraction(label="amount_total_base", text="100.00", confidence=0.95),
                FieldExtraction(label="amount_total_tax", text="13.00", confidence=0.95),
                FieldExtraction(label="amount_due", text="999.00", confidence=0.95),
            ],
            line_items=[
                LineItemRow(
                    row=1,
                    item_description=LineItemCell(text="OIL FILTER"),
                    item_quantity=LineItemCell(text="1.00"),
                    item_amount=LineItemCell(text="100.00"),
                    item_amount_total=LineItemCell(text="100.00"),
                )
            ],
            meta=ExtractionMeta(latency_ms=1200, pages=1),
        )
        res.warnings = validate_extraction(res)
        saved = repo.save_extraction_result(
            job_id=job_id,
            document_id=doc_id,
            result=res,
            raw_output={},
            overlay_path=f"user-a/{doc_id}/overlays/yolov8x-page-1.png",
        )
        assert any(w["rule"] == "total_mismatch" for w in saved["warnings"])

        # 4. Fetch result + signed URLs
        get_res = client_a.get(f"/api/documents/{doc_id}/result")
        assert get_res.status_code == 200
        body = get_res.json()
        assert body["overlay_url"].startswith("https://storage.local/signed/")
        due_field = next(f for f in body["field_rows"] if f["label"] == "amount_due")

        # 5. Edit amount_due to 113.00 -> FR-4.5 warning clears & correction recorded
        patch_resp = client_a.patch(
            f"/api/fields/{due_field['id']}",
            json={"value": "113.00", "verified": True},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["warnings"] == []
        assert len(repo.corrections) == 1

        # 6. Export JSON & CSV
        exp_json = client_a.get(f"/api/documents/{doc_id}/export?format=json")
        assert exp_json.status_code == 200
        assert "INV-100" in exp_json.text

        exp_csv = client_a.get(f"/api/documents/{doc_id}/export?format=csv")
        assert exp_csv.status_code == 200
        assert "OIL FILTER" in exp_csv.text

        # 7. Cross-user isolation: User B cannot read or delete User A's document/job/field
        client_b = _make_client("user-b", repo, storage, dispatcher)
        assert client_b.get(f"/api/documents/{doc_id}/result").status_code == 404
        assert client_b.get(f"/api/jobs/{job_id}").status_code == 404
        assert (
            client_b.patch(f"/api/fields/{due_field['id']}", json={"value": "0.00"}).status_code
            == 404
        )
        assert client_b.delete(f"/api/documents/{doc_id}").status_code == 404

        # 8. Delete failed documents (only deletes user-a's failed docs, keeps done doc)
        client_a = _make_client("user-a", repo, storage, dispatcher)
        failed_doc, _ = repo.create_document_and_job(
            user_id="user-a",
            filename="broken.pdf",
            storage_path="user-a/broken/original.pdf",
            model="gemma4",
            model_version="final_adapter_v1",
        )
        repo.documents[str(failed_doc["id"])]["status"] = "failed"
        del_failed = client_a.delete("/api/documents/failed")
        assert del_failed.status_code == 200
        assert del_failed.json() == {"deleted": 1}
        assert str(failed_doc["id"]) not in repo.documents
        assert doc_id in repo.documents
    finally:
        app.dependency_overrides.clear()
