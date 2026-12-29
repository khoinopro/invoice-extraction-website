from __future__ import annotations

from abc import ABC, abstractmethod

import httpx
from invoice_schema import ModelName

from app.config import settings

CPU_MODELS: frozenset[str] = frozenset({"yolov8x", "layoutlmv3"})
GPU_MODELS: frozenset[str] = frozenset({"gemma4", "qwen3vl"})


class JobDispatcher(ABC):
    """Dispatches extraction jobs to CPU (Render) or GPU (Modal/RunPod) workers."""

    @abstractmethod
    def enqueue(self, *, job_id: str, document_id: str, model: ModelName) -> None:
        """Send job to the appropriate worker queue."""


class CeleryDispatcher(JobDispatcher):
    def enqueue(self, *, job_id: str, document_id: str, model: ModelName) -> None:
        # Route GPU models to Modal, and CPU models too when not running inline locally
        use_webhook = bool(settings.gpu_worker_url) and (
            model in GPU_MODELS or not settings.local_inline_worker
        )
        if use_webhook:
            headers = {}
            payload: dict[str, str] = {
                "job_id": job_id,
                "document_id": document_id,
                "model": model,
            }
            if settings.gpu_worker_secret:
                headers["X-Worker-Secret"] = settings.gpu_worker_secret
                payload["worker_secret"] = settings.gpu_worker_secret
            httpx.post(
                settings.gpu_worker_url,
                json=payload,
                headers=headers,
                timeout=15.0,
            ).raise_for_status()
            return

        if settings.local_inline_worker:
            import os
            import threading

            os.environ.setdefault("SUPABASE_URL", settings.supabase_url)
            os.environ.setdefault("SUPABASE_SERVICE_ROLE_KEY", settings.supabase_service_role_key)
            os.environ.setdefault("SUPABASE_STORAGE_BUCKET", settings.supabase_storage_bucket)

            from worker.tasks import _execute_extraction_job

            threading.Thread(
                target=_execute_extraction_job,
                args=(job_id, document_id, model),
                daemon=True,
            ).start()
            return

        from celery import Celery

        celery = Celery("invoice_worker", broker=settings.redis_url)
        task_name = (
            "worker.tasks.run_cpu_extraction"
            if model in CPU_MODELS
            else "worker.tasks.run_gpu_extraction"
        )
        queue = "cpu" if model in CPU_MODELS else "gpu"
        celery.send_task(task_name, args=[job_id, document_id, model], queue=queue)


class FakeDispatcher(JobDispatcher):
    """Captures enqueued jobs in memory for tests."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[str, str, ModelName]] = []

    def enqueue(self, *, job_id: str, document_id: str, model: ModelName) -> None:
        self.enqueued.append((job_id, document_id, model))
