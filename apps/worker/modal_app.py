"""Modal serverless GPU worker for Gemma4-E4B LoRA and Qwen3-VL-8B LoRA.

Deploy:
    modal deploy apps/worker/modal_app.py

Required Modal Secret ("invoice-worker-secrets"):
    SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_STORAGE_BUCKET,
    HF_TOKEN, HF_WEIGHTS_REPO, GPU_WORKER_SECRET
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import modal

app = modal.App("invoice-gpu-worker")

weights_volume = modal.Volume.from_name("invoice-weights-vol", create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "git")
    .pip_install(
        "fastapi[standard]>=0.115,<1.0",
        "httpx>=0.27,<1.0",
        "pydantic>=2.7,<3.0",
        "pillow>=10.0",
        "numpy>=1.26",
        "pymupdf>=1.24",
        "celery[redis]>=5.4,<6.0",
        "huggingface_hub>=0.25",
        "json-repair>=0.30",
        "rapidocr-onnxruntime>=1.3",
        "torch>=2.4",
        "transformers>=4.49",
        "peft>=0.18",
        "bitsandbytes>=0.44",
        "accelerate>=1.0",
        "qwen-vl-utils>=0.0.8",
        "unsloth",
    )
    .add_local_dir("packages/schema", remote_path="/app/packages/schema", copy=True)
    .add_local_dir("apps/worker/worker", remote_path="/app/apps/worker/worker", copy=True)
    .add_local_file("apps/worker/pyproject.toml", remote_path="/app/apps/worker/pyproject.toml", copy=True)
    .run_commands("pip install --no-deps -e /app/packages/schema -e /app/apps/worker")
)

SECRET = modal.Secret.from_name("invoice-worker-secrets")


def _ensure_gpu_weights() -> Path:
    """Download Gemma4 & Qwen3-VL adapters once from private HF repo into the Modal Volume."""
    weights_dir = Path("/vol/weights")
    gemma_ready = (weights_dir / "Gemma4" / "final_adapter_v1" / "adapter_config.json").exists()
    qwen_ready = (weights_dir / "Qwen3VL" / "final_adapter" / "adapter_config.json").exists()
    if gemma_ready and qwen_ready:
        return weights_dir

    from huggingface_hub import snapshot_download

    repo_id = os.getenv("HF_WEIGHTS_REPO", "Kldt2k4/invoice-extraction-weights")
    token = os.environ["HF_TOKEN"]
    weights_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(weights_dir),
        allow_patterns=["Gemma4/*", "Qwen3VL/*"],
        token=token,
    )
    weights_volume.commit()
    return weights_dir


@app.cls(
    image=gpu_image,
    gpu=["A10G", "L4", "T4"],
    timeout=600,
    scaledown_window=60,
    volumes={"/vol": weights_volume},
    secrets=[SECRET],
)
class GpuInvoiceWorker:
    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HOME"] = "/vol/hf_cache"
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        weights_dir = _ensure_gpu_weights()
        os.environ["MODEL_WEIGHTS_DIR"] = str(weights_dir)

    @modal.method()
    def run_gpu_job(self, job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
        from worker.tasks import _execute_extraction_job

        return _execute_extraction_job(job_id, document_id, model_name)


@app.function(
    image=gpu_image,
    secrets=[SECRET],
    timeout=30,
)
@modal.fastapi_endpoint(method="POST")
def extract_webhook(
    payload: dict[str, Any],
    x_worker_secret: str | None = None,
) -> dict[str, Any]:
    """Trigger async GPU extraction. Validates shared secret via header or payload."""
    from fastapi import HTTPException

    expected = os.getenv("GPU_WORKER_SECRET", "").strip()
    provided = x_worker_secret or payload.get("worker_secret")
    if expected and provided != expected:
        raise HTTPException(status_code=401, detail="Invalid worker secret.")

    job_id = str(payload["job_id"])
    document_id = str(payload["document_id"])
    model_name = str(payload["model"])
    if model_name not in ("gemma4", "qwen3vl"):
        raise HTTPException(status_code=400, detail=f"Unsupported GPU model: {model_name}")

    GpuInvoiceWorker().run_gpu_job.spawn(job_id, document_id, model_name)
    return {"accepted": True, "job_id": job_id, "model": model_name}
