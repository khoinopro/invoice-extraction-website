# 15. VLM Inference Optimization (Merge-Once + vLLM Prefix Caching)

## 1. Problem Statement
In the current HuggingFace `transformers` + Unsloth path on Modal A10G (24 GB VRAM):
- Each invoice page runs **4 sequential `.generate()` passes** (`identity`, `amounts`, `tax_details`, `line_items`).
- The vision encoder + image prefill runs **4 separate times** per page.
- Python-level decoding runs at **~5–10 tokens/s**, resulting in **~195–240 s per page** (and **~660 s** for a 3-page invoice).

---

## 2. Why "Merge-Once + vLLM"

### 2.1 Merge-Once (LoRA → Merged bf16 Checkpoint on Modal Volume)
Both fine-tuned adapters (`Gemma4/final_adapter_v1` and `Qwen3VL/final_adapter`) use regex `target_modules` covering **vision encoder + special projection layers** (`per_layer_projection`, `linear_fc1`, `qkv`), which vLLM's runtime `--enable-lora` does not support directly.

Instead, a one-time Modal helper merges each LoRA adapter into its bf16 base model (`W_merged = W_base + B @ A`) and commits the merged checkpoint to the persistent Modal Volume (`/vol`):

| Model | Base (bf16) | LoRA Adapter | Merged Volume Path | Est. Disk / VRAM |
|---|---|---|---|---|
| **Gemma4-E4B** | `unsloth/gemma-4-E4B-it` | `/vol/weights/Gemma4/final_adapter_v1` | `/vol/merged/gemma4` | ~16 GB |
| **Qwen3-VL-8B** | `Qwen/Qwen3-VL-8B-Instruct` | `/vol/weights/Qwen3VL/final_adapter` | `/vol/merged/qwen3vl` | ~17.5 GB |

- **Runs once** (~1–2 min per model) and is cached permanently on `/vol/merged/`.
- Preserves **100% of vision + language fine-tuning** with **zero** runtime LoRA overhead.

### 2.2 vLLM with Automatic Prefix Caching (APC)
All 4 compact passes share the exact same prefix: **`[invoice page image + COMPACT_RULES]`**.

- **KV Cache Storage:** Stored directly in **GPU VRAM** inside vLLM's PagedAttention block pool (fixed 16-token pages), keyed by `hash(parent_block, token_ids, image_hash)`. Nothing is written to disk.
- **Prefix Reuse:**
  1. Pass 1 (`identity`) runs the vision encoder + prefill and writes the image + rules KV blocks into VRAM.
  2. Passes 2–4 (`amounts`, `tax_details`, `line_items`) hit the prefix cache immediately, skipping vision encoding + prefill.
  3. All 4 passes for a page can be submitted in **one `llm.generate(prompts_4, ...)` call** using FlashAttention + CUDA graphs at **60–100+ tokens/s**.
- **Eviction:** Cached KV blocks stay in VRAM while the container is warm (`scaledown_window=60`) and are automatically LRU-evicted as new invoices arrive.

---

## 3. Target Modal Topology

To avoid PyTorch / `transformers` / `triton` dependency conflicts between `unsloth` and `vllm`, vLLM runs in its own clean Modal image:

```text
extract_webhook
  ├── yolov8x / layoutlmv3 ──▶ CpuInvoiceWorker  (cpu_image, 4 vCPU, 8 GB RAM)
  └── gemma4 / qwen3vl
        ├── USE_VLLM=true  ──▶ VllmInvoiceWorker (vllm_image, A10G / L4, enable_prefix_caching=True)
        └── fallback       ──▶ GpuInvoiceWorker  (gpu_image, Unsloth/Transformers)
```

### Recommended vLLM Engine Config (24 GB A10G / L4)
```python
LLM(
    model="/vol/merged/gemma4",        # or /vol/merged/qwen3vl
    dtype="bfloat16",
    enable_prefix_caching=True,
    max_model_len=8192,
    gpu_memory_utilization=0.90,
    kv_cache_dtype="fp8",              # doubles KV cache capacity on A10G/L4
    limit_mm_per_prompt={"image": 1},
)
```

---

## 4. Expected Performance Impact

| Workload | Current (`transformers`) | Target (Merge-once + vLLM) |
|---|---|---|
| 1-page invoice (Gemma4 / Qwen3-VL) | ~195–240 s | **~15–30 s** (~8–10× faster) |
| 3-page invoice (Gemma4 / Qwen3-VL) | ~660 s | **~45–80 s** (~8–10× faster) |
| Decode throughput | ~5–10 tok/s | **60–100+ tok/s** |

---

## 5. Implementation Steps
1. **Merge helper (`apps/worker/modal_app.py`):** Add `merge_lora_to_volume(model_name)` using `gpu_image` (bf16 + `PeftModel.merge_and_unload()` → `/vol/merged/{model}` + `weights_volume.commit()`).
2. **vLLM backend (`apps/worker/worker/models/vlm_vllm.py`):** Lightweight vLLM wrapper used by `Gemma4Adapter` and `Qwen3VLAdapter` when `USE_VLLM=1` is set; submits all 4 passes per page with `SamplingParams(temperature=0.0, repetition_penalty=1.12, max_tokens=...)` and records the same Phase 1 `TraceSpan` metrics (`tokens`, `tok_per_s`) and Phase 2 `on_stage` updates.
3. **Modal worker (`apps/worker/modal_app.py`):** Add `vllm_image` + `VllmInvoiceWorker` (`gpu=["A10G", "L4"]`, `timeout=600`, `scaledown_window=60`), routed by `USE_VLLM=true` (keeping `GpuInvoiceWorker` as safe fallback).
4. **Verification:**
   - Run `ruff`, `mypy --strict`, and `pytest`.
   - Compare Phase 1 `Trace` tab latency (`tok_per_s` & total seconds) and extracted field accuracy on the same test invoice (`invoice_CPI007529621.pdf`) before vs after vLLM.
