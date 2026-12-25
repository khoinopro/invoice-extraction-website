"use client";

import type { FieldRow } from "@/lib/api";

interface OverlayViewerProps {
  imageUrl?: string | null;
  fields: FieldRow[];
  selectedLabel: string | null;
  onSelectLabel: (label: string) => void;
}

export function OverlayViewer({
  imageUrl,
  fields,
  selectedLabel,
  onSelectLabel,
}: OverlayViewerProps) {
  if (!imageUrl) {
    return (
      <div className="panel empty-viewer">
        <p className="muted">No rendered overlay available yet for this document.</p>
      </div>
    );
  }

  return (
    <div className="panel viewer-panel">
      <div className="panel-header">
        <h2>Annotated Invoice Overlay</h2>
        <span className="muted">Click any box or field row to highlight</span>
      </div>
      <div className="overlay-stage">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={imageUrl} alt="Invoice overlay" className="overlay-img" />
        <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" className="overlay-svg">
          {fields.map((f) => {
            if (!f.bbox || f.bbox.length !== 4) return null;
            const [x0, y0, x1, y1] = f.bbox;
            const active = selectedLabel === f.label;
            return (
              <rect
                key={f.id}
                x={x0 * 1000}
                y={y0 * 1000}
                width={Math.max(2, (x1 - x0) * 1000)}
                height={Math.max(2, (y1 - y0) * 1000)}
                fill={active ? "rgba(37, 99, 235, 0.22)" : "rgba(16, 185, 129, 0.08)"}
                stroke={active ? "#2563eb" : "#10b981"}
                strokeWidth={active ? 4 : 2}
                style={{ cursor: "pointer" }}
                onClick={() => onSelectLabel(f.label)}
              >
                <title>
                  {f.label}: {f.text}
                  {f.confidence != null ? ` (${f.confidence.toFixed(2)})` : ""}
                </title>
              </rect>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
