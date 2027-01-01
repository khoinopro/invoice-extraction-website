import type {
  ModelName,
  NormalizedBBox,
  UnifiedExtractionResult,
  ValidationWarning,
} from "@invoice/schema";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/$/,
  ""
);

export interface DocumentSummary {
  id: string;
  filename: string;
  status: "queued" | "processing" | "done" | "failed";
  page_count: number;
  created_at: string;
}

export interface JobStatus {
  id: string;
  document_id: string;
  model: ModelName;
  model_version: string;
  status: "queued" | "processing" | "done" | "failed";
  stage?: string | null;
  error?: string | null;
  latency_ms?: number | null;
}

export interface FieldRow {
  id: string;
  label: string;
  text: string;
  normalized_value?: string | null;
  page_no: number;
  bbox?: NormalizedBBox | null;
  confidence?: number | null;
  verified: boolean;
}

export interface PageOverlay {
  page_no: number;
  overlay_url: string;
}

export interface DocumentResultResponse {
  document_id: string;
  filename: string;
  original_url: string;
  overlay_url?: string | null;
  page_overlays?: PageOverlay[];
  result: UnifiedExtractionResult;
  warnings: ValidationWarning[];
  field_rows: FieldRow[];
}

function authHeaders(token: string): Record<string, string> {
  return { Authorization: `Bearer ${token}` };
}

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = (await resp.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function uploadDocument(
  token: string,
  file: File,
  model: ModelName
): Promise<{ document_id: string; job_id: string; model: ModelName; status: string }> {
  const form = new FormData();
  form.append("file", file);
  form.append("model", model);
  const resp = await fetch(`${API_BASE}/api/documents`, {
    method: "POST",
    headers: authHeaders(token),
    body: form,
  });
  return handleJson(resp);
}

export async function listDocuments(token: string): Promise<DocumentSummary[]> {
  const resp = await fetch(`${API_BASE}/api/documents`, {
    headers: authHeaders(token),
  });
  const data = await handleJson<{ documents: DocumentSummary[] }>(resp);
  return data.documents;
}

export async function deleteDocument(token: string, documentId: string): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/documents/${documentId}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
  await handleJson<{ deleted: boolean }>(resp);
}

export async function deleteFailedDocuments(token: string): Promise<number> {
  const resp = await fetch(`${API_BASE}/api/documents/failed`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
  const data = await handleJson<{ deleted: number }>(resp);
  return data.deleted;
}

export async function getJobStatus(token: string, jobId: string): Promise<JobStatus> {
  const resp = await fetch(`${API_BASE}/api/jobs/${jobId}`, {
    headers: authHeaders(token),
  });
  return handleJson(resp);
}

export async function getDocumentResult(
  token: string,
  documentId: string
): Promise<DocumentResultResponse> {
  const resp = await fetch(`${API_BASE}/api/documents/${documentId}/result`, {
    headers: authHeaders(token),
  });
  return handleJson(resp);
}

export async function patchField(
  token: string,
  fieldId: string,
  patch: { value?: string; verified?: boolean }
): Promise<{ field: FieldRow; warnings: ValidationWarning[] }> {
  const resp = await fetch(`${API_BASE}/api/fields/${fieldId}`, {
    method: "PATCH",
    headers: {
      ...authHeaders(token),
      "Content-Type": "application/json",
    },
    body: JSON.stringify(patch),
  });
  return handleJson(resp);
}

export async function downloadExport(
  token: string,
  documentId: string,
  format: "json" | "csv"
): Promise<void> {
  const resp = await fetch(
    `${API_BASE}/api/documents/${documentId}/export?format=${format}`,
    { headers: authHeaders(token) }
  );
  if (!resp.ok) throw new Error(`Export failed: ${resp.statusText}`);
  const blob = await resp.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${documentId}.${format}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
