from __future__ import annotations

import os
from typing import Any

from celery import Celery

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery("invoice_worker", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.task_routes = {
    "worker.tasks.run_cpu_extraction": {"queue": "cpu"},
    "worker.tasks.run_gpu_extraction": {"queue": "gpu"},
}


@celery_app.task(name="worker.tasks.ping")
def ping() -> dict[str, Any]:
    return {"status": "pong"}
