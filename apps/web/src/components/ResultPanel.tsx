"use client";

import { useState } from "react";
import { LINE_ITEM_FIELDS, type TraceSpan } from "@invoice/schema";
import type { DocumentResultResponse, FieldRow } from "@/lib/api";

function formatDuration(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${ms}ms`;
}

function formatSpanDetail(span: TraceSpan): string {
  const d = span.detail;
  if (!d) return "";
  const parts: string[] = [];
  if (typeof d.tokens === "number") {
    const maxPart = typeof d.max_tokens === "number" ? `/${d.max_tokens}` : "";
    parts.push(`${d.tokens}${maxPart} tok`);
  }
  if (typeof d.tok_per_s === "number") {
    parts.push(`${d.tok_per_s} tok/s`);
  }
  if (typeof d.pages === "number") {
    parts.push(`${d.pages} pg`);
  }
  if (d.cold_start === true) {
    parts.push("cold start");
  } else if (d.cold_start === false) {
    parts.push("warm");
  }
  return parts.join(" · ");
}

interface ResultPanelProps {
  data: DocumentResultResponse;
  selectedLabel: string | null;
  onSelectLabel: (label: string) => void;
  onSaveField: (fieldId: string, value: string, verified: boolean) => Promise<void>;
  onExport: (format: "json" | "csv") => Promise<void>;
}

export function ResultPanel({
  data,
  selectedLabel,
  onSelectLabel,
  onSaveField,
  onExport,
}: ResultPanelProps) {
  const [tab, setTab] = useState<"fields" | "items" | "trace" | "json">("fields");
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [savingId, setSavingId] = useState<string | null>(null);

  const timings = data.result.meta.timings ?? [];
  const totalTraceMs = timings.reduce((acc, s) => acc + s.duration_ms, 0);

  const warningsByField = new Map<string, string[]>();
  for (const w of data.warnings) {
    const existing = warningsByField.get(w.field) ?? [];
    existing.push(w.message);
    warningsByField.set(w.field, existing);
  }

  async function saveRow(row: FieldRow, verified: boolean) {
    setSavingId(row.id);
    try {
      const val = drafts[row.id] ?? row.text;
      await onSaveField(row.id, val, verified);
    } finally {
      setSavingId(null);
    }
  }

  return (
    <div className="panel result-panel">
      <div className="panel-header">
        <div>
          <h2>{data.filename}</h2>
          <span className="muted">
            Model: <strong>{data.result.model}</strong> ({data.result.model_version})
            {data.result.meta.latency_ms != null
              ? ` · ${(data.result.meta.latency_ms / 1000).toFixed(2)}s`
              : ""}
          </span>
        </div>
        <div className="btn-row">
          <button type="button" className="btn" onClick={() => onExport("json")}>
            Export JSON
          </button>
          <button type="button" className="btn" onClick={() => onExport("csv")}>
            Export CSV
          </button>
        </div>
      </div>

      {data.warnings.length > 0 && (
        <div className="alert warn">
          <strong>{data.warnings.length} validation warning(s)</strong>
          <ul>
            {data.warnings.map((w, idx) => (
              <li key={`${w.rule}-${idx}`}>
                <code>{w.field}</code>: {w.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="tabs">
        <button
          type="button"
          className={tab === "fields" ? "tab active" : "tab"}
          onClick={() => setTab("fields")}
        >
          General Fields ({data.field_rows.length})
        </button>
        <button
          type="button"
          className={tab === "items" ? "tab active" : "tab"}
          onClick={() => setTab("items")}
        >
          Line Items ({data.result.line_items.length})
        </button>
        <button
          type="button"
          className={tab === "trace" ? "tab active" : "tab"}
          onClick={() => setTab("trace")}
        >
          Trace ({timings.length})
        </button>
        <button
          type="button"
          className={tab === "json" ? "tab active" : "tab"}
          onClick={() => setTab("json")}
        >
          Raw JSON
        </button>
      </div>

      {tab === "fields" && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Field</th>
                <th>Value</th>
                <th>Conf</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {data.field_rows.map((row) => {
                const fieldWarns = warningsByField.get(row.label) ?? [];
                const active = selectedLabel === row.label;
                return (
                  <tr
                    key={row.id}
                    className={active ? "row-selected" : undefined}
                    onClick={() => onSelectLabel(row.label)}
                  >
                    <td>
                      <code>{row.label}</code>
                      {fieldWarns.length > 0 && (
                        <span className="badge warn" title={fieldWarns.join("\n")}>
                          !
                        </span>
                      )}
                    </td>
                    <td>
                      <input
                        type="text"
                        value={drafts[row.id] ?? row.text}
                        onChange={(e) =>
                          setDrafts((prev) => ({ ...prev, [row.id]: e.target.value }))
                        }
                      />
                    </td>
                    <td>
                      {row.confidence != null ? (
                        <span className={row.confidence < 0.5 ? "badge warn" : "badge ok"}>
                          {(row.confidence * 100).toFixed(0)}%
                        </span>
                      ) : (
                        <span className="muted">n/a</span>
                      )}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn small"
                        disabled={savingId === row.id}
                        onClick={(e) => {
                          e.stopPropagation();
                          void saveRow(row, true);
                        }}
                      >
                        {row.verified ? "Verified ✓" : savingId === row.id ? "..." : "Save"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {tab === "items" && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                {LINE_ITEM_FIELDS.map((col) => (
                  <th key={col}>{col.replace("item_", "")}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.result.line_items.map((item) => (
                <tr key={item.row}>
                  <td>{item.row}</td>
                  {LINE_ITEM_FIELDS.map((col) => {
                    const cell = item[col];
                    return <td key={col}>{cell?.text ?? "—"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "trace" && (
        <div className="table-wrap">
          {timings.length === 0 ? (
            <p className="muted" style={{ padding: "0.75rem 0" }}>
              No timing trace recorded for this document (processed before tracing was enabled).
            </p>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
              <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
                <span className="muted">
                  Total traced: <strong>{formatDuration(totalTraceMs)}</strong>
                </span>
                {data.result.meta.cold_start != null && (
                  <span className={data.result.meta.cold_start ? "badge warn" : "badge ok"}>
                    {data.result.meta.cold_start ? "Cold start" : "Warm container"}
                  </span>
                )}
              </div>
              {timings.map((span, idx) => {
                const pct = totalTraceMs > 0 ? (span.duration_ms / totalTraceMs) * 100 : 0;
                const detailText = formatSpanDetail(span);
                const isSlowest =
                  totalTraceMs > 0 &&
                  span.duration_ms === Math.max(...timings.map((s) => s.duration_ms));
                return (
                  <div
                    key={`${span.step}-${idx}`}
                    style={{ display: "flex", flexDirection: "column", gap: "0.2rem" }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        fontSize: "0.85rem",
                        gap: "0.5rem",
                      }}
                    >
                      <span>
                        <code>{span.step}</code>
                        {detailText ? <span className="muted"> · {detailText}</span> : null}
                      </span>
                      <span style={{ whiteSpace: "nowrap" }}>
                        <strong>{formatDuration(span.duration_ms)}</strong>{" "}
                        <span className="muted">({pct.toFixed(1)}%)</span>
                      </span>
                    </div>
                    <div
                      style={{
                        height: 8,
                        borderRadius: 4,
                        background: "var(--border)",
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: `${Math.max(pct, span.duration_ms > 0 ? 1.5 : 0)}%`,
                          height: "100%",
                          background: isSlowest ? "#d97706" : "#2563eb",
                          borderRadius: 4,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {tab === "json" && (
        <pre className="json-view">{JSON.stringify(data.result, null, 2)}</pre>
      )}
    </div>
  );
}
