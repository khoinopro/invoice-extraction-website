"""Upload or download fine-tuned model weights to/from a private Hugging Face Hub repo.

Usage:
    python scripts/sync_weights.py upload
    python scripts/sync_weights.py download --only cpu
    python scripts/sync_weights.py download --only gpu
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

DEFAULT_REPO_ID = "Kldt2k4/invoice-extraction-weights"
DEFAULT_LOCAL_DIR = Path("model weight")

ALLOW_PATTERNS: dict[str, list[str]] = {
    "all": ["Gemma4/*", "Qwen3VL/*", "LayoutLMv3/*", "Yolov8x/*"],
    "cpu": ["LayoutLMv3/*", "Yolov8x/*"],
    "gpu": ["Gemma4/*", "Qwen3VL/*"],
}


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Sync fine-tuned weights with Hugging Face Hub.")
    parser.add_argument("action", choices=("upload", "download"))
    parser.add_argument(
        "--repo-id",
        default=os.getenv("HF_WEIGHTS_REPO", DEFAULT_REPO_ID),
        help="Hugging Face model repo ID.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path(os.getenv("MODEL_WEIGHTS_DIR", str(DEFAULT_LOCAL_DIR))),
        help="Local weights directory.",
    )
    parser.add_argument(
        "--only",
        choices=("all", "cpu", "gpu"),
        default="all",
        help="Subset of model weights to download (cpu=YOLO+LayoutLMv3, gpu=Gemma4+Qwen3VL).",
    )
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN is not set in environment or .env.")

    if args.action == "upload":
        if not args.local_dir.exists():
            raise SystemExit(f"Local weights folder not found: {args.local_dir}")
        api = HfApi(token=token)
        print(f"Uploading {args.local_dir} -> hf://{args.repo_id} (excluding Yolov8s/)...")
        api.upload_folder(
            folder_path=str(args.local_dir),
            repo_id=args.repo_id,
            repo_type="model",
            ignore_patterns=["Yolov8s/*", "**/__pycache__/*", "*.tmp"],
            commit_message="Upload fine-tuned invoice extraction model weights",
        )
        print("Upload complete.")
    else:
        args.local_dir.mkdir(parents=True, exist_ok=True)
        patterns = ALLOW_PATTERNS[args.only]
        print(f"Downloading hf://{args.repo_id} ({args.only}) -> {args.local_dir}...")
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="model",
            local_dir=str(args.local_dir),
            allow_patterns=patterns,
            token=token,
        )
        print("Download complete.")


if __name__ == "__main__":
    main()
