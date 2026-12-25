"use client";

import { useState } from "react";
import { LINE_ITEM_FIELDS } from "@invoice/schema";
import type { DocumentResultResponse, FieldRow } from "@/lib/api";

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
  const [tab, setTab] = useState<"fields" | "items" | "json">("fields");
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [savingId, setSavingId] = useState<string | null>(null);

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

      {tab === "json" && (
        <pre className="json-view">{JSON.stringify(data.result, null, 2)}</pre>
      )}
    </div>
  );
}
