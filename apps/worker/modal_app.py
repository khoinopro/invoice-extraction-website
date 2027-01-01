"""Modal serverless worker for all 4 fine-tuned models (CPU: YOLOv8x/LayoutLMv3, GPU: Gemma4/Qwen3-VL).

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

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "setuptools<81",
        "fastapi[standard]>=0.115,<1.0",
        "httpx>=0.27,<1.0",
        "pydantic>=2.7,<3.0",
        "pillow>=10.0",
        "numpy>=1.26",
        "pymupdf>=1.24",
        "celery[redis]>=5.4,<6.0",
        "huggingface_hub>=0.25",
        "opencv-python-headless",
        "scipy",
        "matplotlib",
        "pandas",
        "tqdm",
        "thop",
        "psutil",
        "seaborn",
        "torch>=2.4",
        "torchvision",
        "transformers>=4.49",
        "paddlepaddle",
        "paddleocr",
    )
    .add_local_dir("packages/schema", remote_path="/app/packages/schema", copy=True)
    .add_local_dir("apps/worker/worker", remote_path="/app/apps/worker/worker", copy=True)
    .add_local_dir("apps/worker/vendor", remote_path="/app/apps/worker/vendor", copy=True)
    .add_local_file(
        "apps/worker/pyproject.toml",
        remote_path="/app/apps/worker/pyproject.toml",
        copy=True,
    )
    .run_commands("pip install --no-deps -e /app/packages/schema -e /app/apps/worker")
    .env(
        {
            "UNSLOTH_COMPILE_DISABLE": "1",
            "TORCH_COMPILE_DISABLE": "1",
            "TORCHDYNAMO_DISABLE": "1",
        }
    )
)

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
    .add_local_file(
        "apps/worker/pyproject.toml",
        remote_path="/app/apps/worker/pyproject.toml",
        copy=True,
    )
    .run_commands("pip install --no-deps -e /app/packages/schema -e /app/apps/worker")
    .env(
        {
            "UNSLOTH_COMPILE_DISABLE": "1",
            "TORCH_COMPILE_DISABLE": "1",
            "TORCHDYNAMO_DISABLE": "1",
        }
    )
)

vllm_image = (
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
        "qwen-vl-utils>=0.0.8",
        "vllm>=0.19.0",
    )
    .run_commands("pip install --upgrade 'transformers>=5.5.0'")
    .add_local_dir("packages/schema", remote_path="/app/packages/schema", copy=True)
    .add_local_dir("apps/worker/worker", remote_path="/app/apps/worker/worker", copy=True)
    .add_local_file(
        "apps/worker/pyproject.toml",
        remote_path="/app/apps/worker/pyproject.toml",
        copy=True,
    )
    .run_commands("pip install --no-deps -e /app/packages/schema -e /app/apps/worker")
)

SECRET = modal.Secret.from_name("invoice-worker-secrets")


def _ensure_weights(subset: str) -> Path:
    """Download model weights once from private HF repo into the Modal Volume."""
    weights_dir = Path("/vol/weights")
    if subset == "cpu":
        ready = (weights_dir / "Yolov8x" / "best.pt").exists() and (
            weights_dir / "LayoutLMv3" / "model.bin"
        ).exists()
        patterns = ["Yolov8x/*", "LayoutLMv3/*"]
    else:
        ready = (weights_dir / "Gemma4" / "final_adapter_v1" / "adapter_config.json").exists() and (
            weights_dir / "Qwen3VL" / "final_adapter" / "adapter_config.json"
        ).exists()
        patterns = ["Gemma4/*", "Qwen3VL/*"]

    if ready:
        return weights_dir

    from huggingface_hub import snapshot_download

    repo_id = os.getenv("HF_WEIGHTS_REPO", "Kldt2k4/invoice-extraction-weights")
    token = os.environ["HF_TOKEN"]
    weights_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(weights_dir),
        allow_patterns=patterns,
        token=token,
    )
    weights_volume.commit()
    return weights_dir


@app.cls(
    image=cpu_image,
    cpu=4.0,
    memory=8192,
    timeout=600,
    scaledown_window=60,
    volumes={"/vol": weights_volume},
    secrets=[SECRET],
)
class CpuInvoiceWorker:
    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HOME"] = "/vol/hf_cache"
        os.environ["FLAGS_use_mkldnn"] = "0"
        weights_dir = _ensure_weights("cpu")
        os.environ["MODEL_WEIGHTS_DIR"] = str(weights_dir)

    @modal.method()
    def run_cpu_job(self, job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
        from worker.tasks import _execute_extraction_job

        return _execute_extraction_job(job_id, document_id, model_name)


@app.cls(
    image=gpu_image,
    gpu=["A10G", "L4", "T4"],
    timeout=900,
    scaledown_window=60,
    volumes={"/vol": weights_volume},
    secrets=[SECRET],
)
class GpuInvoiceWorker:
    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HOME"] = "/vol/hf_cache"
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        weights_dir = _ensure_weights("gpu")
        os.environ["MODEL_WEIGHTS_DIR"] = str(weights_dir)

    @modal.method()
    def run_gpu_job(self, job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
        from worker.tasks import _execute_extraction_job

        return _execute_extraction_job(job_id, document_id, model_name)

    @modal.method()
    def merge_lora_to_volume(self, model_name: str) -> str:
        """One-time merge of bf16 base model + LoRA adapter into /vol/merged/<model_name>."""
        out_dir = Path("/vol/merged") / model_name
        if (out_dir / "config.json").exists():
            return str(out_dir)

        from unsloth import FastVisionModel  # noqa: I001

        import torch  # noqa: I001
        from peft import PeftModel  # noqa: I001

        weights_dir = _ensure_weights("gpu")
        if model_name == "gemma4":
            base_id = "unsloth/gemma-4-E4B-it"
            adapter_dir = weights_dir / "Gemma4" / "final_adapter_v1"
        elif model_name == "qwen3vl":
            base_id = "Qwen/Qwen3-VL-8B-Instruct"
            adapter_dir = weights_dir / "Qwen3VL" / "final_adapter"
        else:
            raise ValueError(f"Unsupported VLM model for merge: {model_name}")

        print(f"[merge] Merging {base_id} + {adapter_dir} -> {out_dir} ...", flush=True)
        base_model, processor = FastVisionModel.from_pretrained(
            base_id,
            load_in_4bit=False,
            dtype=torch.bfloat16,
        )
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        out_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        processor.save_pretrained(str(out_dir))
        weights_volume.commit()
        print(f"[merge] Saved merged bf16 checkpoint to {out_dir}", flush=True)
        return str(out_dir)


@app.cls(
    image=vllm_image,
    gpu=["A10G", "L4"],
    timeout=600,
    scaledown_window=60,
    volumes={"/vol": weights_volume},
    secrets=[SECRET],
)
class VllmInvoiceWorker:
    @modal.enter()
    def setup(self) -> None:
        os.environ["HF_HOME"] = "/vol/hf_cache"
        weights_dir = _ensure_weights("gpu")
        os.environ["MODEL_WEIGHTS_DIR"] = str(weights_dir)

    @modal.method()
    def run_gpu_job(self, job_id: str, document_id: str, model_name: str) -> dict[str, Any]:
        merged_dir = Path("/vol/merged") / model_name
        weights_volume.reload()
        if not (merged_dir / "config.json").exists():
            GpuInvoiceWorker().merge_lora_to_volume.remote(model_name)
            weights_volume.reload()

        os.environ["USE_VLLM"] = "1"
        os.environ["VLLM_MERGED_DIR"] = str(merged_dir)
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
    """Trigger async extraction on Modal (CPU for YOLOv8x/LayoutLMv3, vLLM/GPU for VLMs)."""
    from fastapi import HTTPException

    expected = os.getenv("GPU_WORKER_SECRET", "").strip()
    provided = x_worker_secret or payload.get("worker_secret")
    if expected and provided != expected:
        raise HTTPException(status_code=401, detail="Invalid worker secret.")

    job_id = str(payload["job_id"])
    document_id = str(payload["document_id"])
    model_name = str(payload["model"])
    if model_name in ("yolov8x", "layoutlmv3"):
        CpuInvoiceWorker().run_cpu_job.spawn(job_id, document_id, model_name)
    elif model_name in ("gemma4", "qwen3vl"):
        if os.getenv("DISABLE_VLLM", "").strip().lower() in ("1", "true", "yes"):
            GpuInvoiceWorker().run_gpu_job.spawn(job_id, document_id, model_name)
        else:
            VllmInvoiceWorker().run_gpu_job.spawn(job_id, document_id, model_name)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")

    return {"accepted": True, "job_id": job_id, "model": model_name}
