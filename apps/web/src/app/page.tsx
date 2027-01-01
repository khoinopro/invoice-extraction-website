"use client";

import { useCallback, useEffect, useState } from "react";
import type { ModelName } from "@invoice/schema";
import { AuthPanel } from "@/components/AuthPanel";
import { OverlayViewer } from "@/components/OverlayViewer";
import { ResultPanel } from "@/components/ResultPanel";
import { UploadBar } from "@/components/UploadBar";
import {
  deleteDocument,
  deleteFailedDocuments,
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

  const getFreshToken = useCallback(async (): Promise<string | null> => {
    const supabase = getSupabaseClient();
    const { data } = await supabase.auth.getSession();
    let session = data.session;
    const nowSec = Math.floor(Date.now() / 1000);
    if (!session || (session.expires_at != null && session.expires_at - nowSec < 60)) {
      const refreshed = await supabase.auth.refreshSession();
      session = refreshed.data.session;
    }
    const fresh = session?.access_token ?? null;
    if (fresh !== token) {
      setToken(fresh);
      setUserEmail(session?.user?.email ?? null);
    }
    return fresh;
  }, [token]);

  useEffect(() => {
    void loadSession();
    try {
      const supabase = getSupabaseClient();
      const { data } = supabase.auth.onAuthStateChange((_event, session) => {
        setToken(session?.access_token ?? null);
        setUserEmail(session?.user?.email ?? null);
      });
      return () => {
        data.subscription.unsubscribe();
      };
    } catch {
      return undefined;
    }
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
    const jwt = await getFreshToken();
    if (!jwt) return;
    setSelectedDocId(docId);
    setSelectedLabel(null);
    setError(null);
    try {
      const res = await getDocumentResult(jwt, docId);
      setResultData(res);
    } catch (err) {
      setResultData(null);
      setError(err instanceof Error ? err.message : "Result not available yet.");
    }
  }

  async function handleUpload(file: File, model: ModelName) {
    const jwt = await getFreshToken();
    if (!jwt) return;
    setBusy(true);
    setError(null);
    setStatusMsg(`Uploading ${file.name} for ${model}...`);
    try {
      const created = await uploadDocument(jwt, file, model);
      setStatusMsg(`Queued job ${created.job_id.slice(0, 8)} (${model})...`);
      await refreshDocs(jwt);

      // Poll job status until done or failed (up to 15 min for multi-page VLMs)
      const startedMs = Date.now();
      for (let i = 0; i < 300; i++) {
        await new Promise((r) => setTimeout(r, 3000));
        const pollJwt = (await getFreshToken()) ?? jwt;
        const job = await getJobStatus(pollJwt, created.job_id);
        const elapsedSec = Math.round((Date.now() - startedMs) / 1000);
        const stageText = job.stage ? ` · ${job.stage}` : "";
        setStatusMsg(`Job ${job.status}${stageText} · ${elapsedSec}s elapsed`);
        if (job.status === "done") {
          setStatusMsg(null);
          await refreshDocs(pollJwt);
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
    const jwt = await getFreshToken();
    if (!jwt || !resultData) return;
    const updated = await patchField(jwt, fieldId, { value, verified });
    setResultData({
      ...resultData,
      warnings: updated.warnings,
      field_rows: resultData.field_rows.map((r) => (r.id === fieldId ? updated.field : r)),
    });
  }

  async function handleExport(format: "json" | "csv") {
    const jwt = await getFreshToken();
    if (!jwt || !resultData) return;
    await downloadExport(jwt, resultData.document_id, format);
  }

  async function handleDeleteOne(docId: string) {
    const jwt = await getFreshToken();
    if (!jwt) return;
    setError(null);
    try {
      await deleteDocument(jwt, docId);
      setDocs((prev) => prev.filter((d) => d.id !== docId));
      if (selectedDocId === docId) {
        setSelectedDocId(null);
        setResultData(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }

  async function handleClearFailed() {
    const jwt = await getFreshToken();
    if (!jwt) return;
    setError(null);
    try {
      await deleteFailedDocuments(jwt);
      setDocs((prev) => prev.filter((d) => d.status !== "failed"));
      if (selectedDocId && docs.some((d) => d.id === selectedDocId && d.status === "failed")) {
        setSelectedDocId(null);
        setResultData(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear failed documents.");
    }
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
              {docs.some((d) => d.status === "failed") && (
                <button
                  type="button"
                  className="btn small"
                  onClick={() => void handleClearFailed()}
                  title="Delete all failed documents"
                >
                  Clear failed ({docs.filter((d) => d.status === "failed").length})
                </button>
              )}
            </div>
            {docs.length === 0 ? (
              <p className="muted">Upload your first invoice PDF above.</p>
            ) : (
              <ul className="doc-list">
                {docs.map((d) => (
                  <li key={d.id} style={{ display: "flex", gap: "0.35rem", alignItems: "center" }}>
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
                    {d.status === "failed" && (
                      <button
                        type="button"
                        className="btn small"
                        style={{ padding: "0.35rem 0.5rem", flexShrink: 0 }}
                        onClick={() => void handleDeleteOne(d.id)}
                        title="Delete failed document"
                        aria-label={`Delete ${d.filename}`}
                      >
                        ×
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </aside>

          <OverlayViewer
            imageUrl={resultData?.overlay_url ?? resultData?.original_url}
            pageOverlays={resultData?.page_overlays}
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
              onExport={(fmt) => handleExport(fmt)}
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
