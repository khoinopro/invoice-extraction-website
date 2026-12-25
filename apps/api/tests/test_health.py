from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["general_fields_count"] == 18
    assert body["line_item_fields_count"] == 6
    assert set(body["models"]) == {"gemma4", "qwen3vl", "layoutlmv3", "yolov8x"}
