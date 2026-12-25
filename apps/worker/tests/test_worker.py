from __future__ import annotations

from worker.celery_app import celery_app, ping
from worker.models.base import ModelAdapter


def test_celery_routes_and_ping() -> None:
    routes = celery_app.conf.task_routes
    assert routes["worker.tasks.run_cpu_extraction"]["queue"] == "cpu"
    assert routes["worker.tasks.run_gpu_extraction"]["queue"] == "gpu"
    assert ping() == {"status": "pong"}
    assert hasattr(ModelAdapter, "predict")
