"use client";

import { useEffect, useState } from "react";
import type { FieldRow, PageOverlay } from "@/lib/api";

interface OverlayViewerProps {
  imageUrl?: string | null;
  pageOverlays?: PageOverlay[];
  fields: FieldRow[];
  selectedLabel: string | null;
  onSelectLabel: (label: string) => void;
}

export function OverlayViewer({
  imageUrl,
  pageOverlays,
  fields,
  selectedLabel,
  onSelectLabel,
}: OverlayViewerProps) {
  const pages: PageOverlay[] =
    pageOverlays && pageOverlays.length > 0
      ? pageOverlays
      : imageUrl
        ? [{ page_no: 1, overlay_url: imageUrl }]
        : [];

  const [activePage, setActivePage] = useState<number>(pages[0]?.page_no ?? 1);

  useEffect(() => {
    setActivePage(pages[0]?.page_no ?? 1);
    // Reset to first page whenever the selected document's overlay URL changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl, pageOverlays?.length]);

  const current = pages.find((p) => p.page_no === activePage) ?? pages[0];
  if (!current) {
    return (
      <div className="panel empty-viewer">
        <p className="muted">No rendered overlay available yet for this document.</p>
      </div>
    );
  }

  const pageFields = fields.filter((f) => (f.page_no ?? 1) === current.page_no);

  return (
    <div className="panel viewer-panel">
      <div className="panel-header">
        <h2>Annotated Invoice Overlay</h2>
        {pages.length > 1 ? (
          <div className="btn-row" style={{ gap: "0.35rem" }}>
            {pages.map((p) => (
              <button
                key={p.page_no}
                type="button"
                className={p.page_no === current.page_no ? "btn small primary" : "btn small"}
                onClick={() => setActivePage(p.page_no)}
              >
                Page {p.page_no}
              </button>
            ))}
          </div>
        ) : (
          <span className="muted">Click any box or field row to highlight</span>
        )}
      </div>
      <div className="overlay-stage">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={current.overlay_url}
          alt={`Invoice overlay page ${current.page_no}`}
          className="overlay-img"
        />
        <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" className="overlay-svg">
          {pageFields.map((f) => {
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
