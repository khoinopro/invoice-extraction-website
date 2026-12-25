"use client";

import { useState, type FormEvent } from "react";
import type { ModelName } from "@invoice/schema";

const MODEL_OPTIONS: { value: ModelName; label: string; hint: string }[] = [
  { value: "yolov8x", label: "YOLOv8x (6-ch Chargrid)", hint: "CPU · PaddleOCR" },
  { value: "layoutlmv3", label: "LayoutLMv3 (49 BIO)", hint: "CPU · PaddleOCR" },
  { value: "gemma4", label: "Gemma4-E4B LoRA", hint: "GPU · RapidOCR" },
  { value: "qwen3vl", label: "Qwen3-VL-8B LoRA", hint: "GPU · RapidOCR" },
];

interface UploadBarProps {
  busy: boolean;
  onUpload: (file: File, model: ModelName) => Promise<void>;
}

export function UploadBar({ busy, onUpload }: UploadBarProps) {
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState<ModelName>("yolov8x");

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file) return;
    await onUpload(file, model);
    setFile(null);
  }

  return (
    <form onSubmit={handleSubmit} className="upload-bar">
      <label className="file-drop">
        <input
          type="file"
          accept=".pdf,image/png,image/jpeg"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          disabled={busy}
        />
        <span>{file ? file.name : "Choose invoice PDF / PNG / JPG (≤ 20 MB)"}</span>
      </label>

      <select
        value={model}
        onChange={(e) => setModel(e.target.value as ModelName)}
        disabled={busy}
        aria-label="Select extraction model"
      >
        {MODEL_OPTIONS.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label} ({opt.hint})
          </option>
        ))}
      </select>

      <button type="submit" className="btn primary" disabled={!file || busy}>
        {busy ? "Processing..." : "Extract Invoice"}
      </button>
    </form>
  );
}
