// Typed client for the FastAPI backend. Types mirror the Pydantic models in backend/app.

export type Method = "otsu" | "local" | "watershed";

export interface SegmentParams {
  method: Method;
  sigma: number;
  min_size: number;
  block_size: number;
  min_distance: number;
}

export interface Metrics {
  object_count: number;
  median_area_px: number;
  area_cv: number;
  mean_solidity: number;
  touching_border: number;
  suspected_merged: number;
}

export interface ImageInfo {
  id: string;
  width: number;
  height: number;
}

export interface SegmentResult {
  width: number;
  height: number;
  labels_b64: string;
  metrics: Metrics;
}

export interface Proposal {
  params: SegmentParams;
  expected_object_count: number;
  rationale: string;
  check_by_eye: string[];
}

export interface ToolCall {
  tool: string;
  input: Record<string, unknown>;
  output: string;
  is_error: boolean;
}

export interface AgentResponse {
  proposal: Proposal;
  trace: ToolCall[];
  trials: { params: SegmentParams; metrics: Metrics }[];
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const body = await r.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new Error(`${r.status}: ${detail}`);
  }
  return r.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  defaults: () => call<SegmentParams>("/api/defaults"),
  sample: (seed = 0) => call<ImageInfo>(`/api/images/sample?seed=${seed}`, { method: "POST" }),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<ImageInfo>("/api/images", { method: "POST", body: fd });
  },
  imageUrl: (id: string) => `/api/images/${id}.png`,
  segment: (id: string, p: SegmentParams) => call<SegmentResult>(`/api/images/${id}/segment`, json(p)),
  agent: (id: string, goal: string) => call<AgentResponse>(`/api/images/${id}/agent`, json({ goal })),
};
