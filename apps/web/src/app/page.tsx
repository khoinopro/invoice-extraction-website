"use client";

import { useCallback, useEffect, useState } from "react";
import type { ModelName } from "@invoice/schema";
import { AuthPanel } from "@/components/AuthPanel";
import { OverlayViewer } from "@/components/OverlayViewer";
import { ResultPanel } from "@/components/ResultPanel";
import { UploadBar } from "@/components/UploadBar";
import {
  downloadExport,
  getDocumentResult,
  getJobStatus,
  listDocuments,
  patchField,
  uploadDocument,
  type DocumentResultResponse,
  type DocumentSummary,
} from "@/lib/api";
import { getSupabaseClient } from "@/lib/supabase";

export default function HomePage() {
  const [token, setToken] = useState<string | null>(null);
  const [userEmail, setUserEmail] = useState<string | null>(null);
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [resultData, setResultData] = useState<DocumentResultResponse | null>(null);
  const [selectedLabel, setSelectedLabel] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadSession = useCallback(async () => {
    try {
      const supabase = getSupabaseClient();
      const { data } = await supabase.auth.getSession();
      const session = data.session;
      setToken(session?.access_token ?? null);
      setUserEmail(session?.user?.email ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Supabase configuration error.");
    }
  }, []);

  useEffect(() => {
    void loadSession();
  }, [loadSession]);

  const refreshDocs = useCallback(async (jwt: string) => {
    const items = await listDocuments(jwt);
    setDocs(items);
  }, []);

  useEffect(() => {
    if (!token) return;
    void refreshDocs(token).catch((err) =>
      setError(err instanceof Error ? err.message : "Failed to load documents.")
    );
  }, [token, refreshDocs]);

  async function openDocument(docId: string) {
    if (!token) return;
    setSelectedDocId(docId);
    setSelectedLabel(null);
    setError(null);
    try {
      const res = await getDocumentResult(token, docId);
      setResultData(res);
    } catch (err) {
      setResultData(null);
      setError(err instanceof Error ? err.message : "Result not available yet.");
    }
  }

  async function handleUpload(file: File, model: ModelName) {
    if (!token) return;
    setBusy(true);
    setError(null);
    setStatusMsg(`Uploading ${file.name} for ${model}...`);
    try {
      const created = await uploadDocument(token, file, model);
      setStatusMsg(`Queued job ${created.job_id.slice(0, 8)} (${model})...`);
      await refreshDocs(token);

      // Poll job status until done or failed
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => setTimeout(r, 2000));
        const job = await getJobStatus(token, created.job_id);
        setStatusMsg(`Job status: ${job.status}...`);
        if (job.status === "done") {
          setStatusMsg(null);
          await refreshDocs(token);
          await openDocument(created.document_id);
          return;
        }
        if (job.status === "failed") {
          throw new Error(job.error ?? "Extraction job failed.");
        }
      }
      setStatusMsg("Still processing in background — refresh from the document list shortly.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
      setStatusMsg(null);
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveField(fieldId: string, value: string, verified: boolean) {
    if (!token || !resultData) return;
    const updated = await patchField(token, fieldId, { value, verified });
    setResultData({
      ...resultData,
      warnings: updated.warnings,
      field_rows: resultData.field_rows.map((r) => (r.id === fieldId ? updated.field : r)),
    });
  }

  async function handleSignOut() {
    const supabase = getSupabaseClient();
    await supabase.auth.signOut();
    setToken(null);
    setUserEmail(null);
    setDocs([]);
    setResultData(null);
  }

  if (!token) {
    return (
      <main>
        {error && <div className="alert error" style={{ maxWidth: 420, margin: "1rem auto" }}>{error}</div>}
        <AuthPanel onSignedIn={() => void loadSession()} />
      </main>
    );
  }

  return (
    <>
      <header className="topbar">
        <h1>Invoice Intelligence System</h1>
        <div className="btn-row" style={{ alignItems: "center" }}>
          <span className="muted">{userEmail}</span>
          <button type="button" className="btn small" onClick={() => void handleSignOut()}>
            Sign out
          </button>
        </div>
      </header>

      <main className="shell">
        <UploadBar busy={busy} onUpload={handleUpload} />
        {statusMsg && <div className="alert ok">{statusMsg}</div>}
        {error && <div className="alert error">{error}</div>}

        <div className="workspace">
          <aside className="panel">
            <div className="panel-header">
              <h2>Documents ({docs.length})</h2>
            </div>
            {docs.length === 0 ? (
              <p className="muted">Upload your first invoice PDF above.</p>
            ) : (
              <ul className="doc-list">
                {docs.map((d) => (
                  <li key={d.id}>
                    <button
                      type="button"
                      className={selectedDocId === d.id ? "doc-item active" : "doc-item"}
                      onClick={() => void openDocument(d.id)}
                    >
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                        {d.filename}
                      </span>
                      <span className={d.status === "done" ? "badge ok" : "badge warn"}>
                        {d.status}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </aside>

          <OverlayViewer
            imageUrl={resultData?.overlay_url ?? resultData?.original_url}
            fields={resultData?.field_rows ?? []}
            selectedLabel={selectedLabel}
            onSelectLabel={setSelectedLabel}
          />

          {resultData ? (
            <ResultPanel
              data={resultData}
              selectedLabel={selectedLabel}
              onSelectLabel={setSelectedLabel}
              onSaveField={handleSaveField}
              onExport={(fmt) => downloadExport(token, resultData.document_id, fmt)}
            />
          ) : (
            <div className="panel">
              <h2>Extraction Result</h2>
              <p className="muted">
                Select a processed invoice on the left or upload a new PDF to inspect extracted
                fields, line items, and validation warnings.
              </p>
            </div>
          )}
        </div>
      </main>
    </>
  );
}
