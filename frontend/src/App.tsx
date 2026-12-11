import { useEffect, useMemo, useRef, useState } from "react";
import { api, type AgentResponse, type ImageInfo, type Method, type Metrics, type SegmentParams } from "./api";
import { buildOverlay, decodeLabels, measure } from "./labels";

interface Seg {
  labels: Uint16Array;
  width: number;
  height: number;
  metrics: Metrics;
}

const FIELDS: { key: Exclude<keyof SegmentParams, "method">; label: string; step: number; hint: string; only?: Method }[] = [
  { key: "sigma", label: "Smoothing σ", step: 0.1, hint: "px, 0–10" },
  { key: "min_size", label: "Min size", step: 1, hint: "px, objects below are dropped" },
  { key: "block_size", label: "Block size", step: 2, hint: "odd px window", only: "local" },
  { key: "min_distance", label: "Min distance", step: 1, hint: "px between centres", only: "watershed" },
];

const METRIC_LABELS: [keyof Metrics, string][] = [
  ["object_count", "Objects"],
  ["median_area_px", "Median area (px)"],
  ["area_cv", "Area spread (CV)"],
  ["mean_solidity", "Mean solidity"],
  ["suspected_merged", "Suspected merged"],
  ["touching_border", "Touching border"],
];

export default function App() {
  const [image, setImage] = useState<ImageInfo | null>(null);
  const [params, setParams] = useState<SegmentParams | null>(null);
  const [seg, setSeg] = useState<Seg | null>(null);
  const [removed, setRemoved] = useState<Set<number>>(new Set());
  const [showOverlay, setShowOverlay] = useState(true);
  const [goal, setGoal] = useState("");
  const [agent, setAgent] = useState<AgentResponse | null>(null);
  const [busy, setBusy] = useState<"" | "image" | "segment" | "agent">("");
  const [error, setError] = useState("");
  const [hover, setHover] = useState(0);

  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    api.defaults().then(setParams).catch((e) => setError(String(e)));
  }, []);

  async function run<T>(kind: typeof busy, fn: () => Promise<T>): Promise<T | undefined> {
    setBusy(kind);
    setError("");
    try {
      return await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }

  async function loadImage(get: () => Promise<ImageInfo>) {
    const info = await run("image", get);
    if (!info) return;
    setImage(info);
    setSeg(null);
    setAgent(null);
    setRemoved(new Set());
  }

  async function segment(p: SegmentParams) {
    if (!image) return;
    const r = await run("segment", () => api.segment(image.id, p));
    if (!r) return;
    setSeg({ labels: decodeLabels(r.labels_b64, r.width, r.height), width: r.width, height: r.height, metrics: r.metrics });
    setRemoved(new Set());
  }

  async function askAgent() {
    if (!image) return;
    const r = await run("agent", () => api.agent(image.id, goal));
    if (r) setAgent(r);
  }

  function applyProposal() {
    if (!agent) return;
    setParams(agent.proposal.params);
    segment(agent.proposal.params);
    setAgent(null);
  }

  // draw the overlay whenever labels, removals or visibility change
  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !seg) return;
    c.width = seg.width;
    c.height = seg.height;
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    if (!showOverlay) return;
    const px = buildOverlay(seg.labels, seg.width, seg.height, removed);
    ctx.putImageData(new ImageData(new Uint8ClampedArray(px), seg.width, seg.height), 0, 0);
  }, [seg, removed, showOverlay]);

  function labelAt(e: React.MouseEvent<HTMLCanvasElement>): number {
    if (!seg) return 0;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - rect.left) / rect.width) * seg.width);
    const y = Math.floor(((e.clientY - rect.top) / rect.height) * seg.height);
    return seg.labels[y * seg.width + x] ?? 0;
  }

  // manual correction: click an object to remove it (click again to restore)
  function toggleObject(e: React.MouseEvent<HTMLCanvasElement>) {
    const id = labelAt(e);
    if (!id) return;
    setRemoved((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const rows = useMemo(() => (seg ? measure(seg.labels, seg.width, removed) : []), [seg, removed]);

  function exportCsv() {
    const csv = ["id,area_px,centroid_x,centroid_y", ...rows.map((r) => `${r.id},${r.area_px},${r.centroid_x},${r.centroid_y}`)].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "nuclei.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  const set = <K extends keyof SegmentParams>(k: K, v: SegmentParams[K]) => params && setParams({ ...params, [k]: v });

  return (
    <div className="app">
      <header>
        <h1>Agentic nucleus segmentation</h1>
        <p>An AI agent proposes parameters. You see its reasoning and trials, and you decide.</p>
      </header>

      <main>
        <section className="viewer">
          {image ? (
            <div className="stage">
              <img ref={imgRef} src={api.imageUrl(image.id)} alt="microscopy image" />
              <canvas
                ref={canvasRef}
                onClick={toggleObject}
                onMouseMove={(e) => setHover(labelAt(e))}
                onMouseLeave={() => setHover(0)}
                style={{ cursor: hover ? "pointer" : "default" }}
              />
            </div>
          ) : (
            <div className="empty">Load the sample image or upload a fluorescence image of nuclei.</div>
          )}
          {seg && (
            <div className="viewer-bar">
              <label>
                <input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} /> Overlay
              </label>
              <span>
                {rows.length} kept{removed.size > 0 && ` · ${removed.size} removed by you`}
                {hover > 0 && ` · object #${hover}${removed.has(hover) ? " (removed)" : ""}`}
              </span>
              <span className="muted">Click an object to remove or restore it</span>
            </div>
          )}
        </section>

        <aside>
          <div className="card">
            <h2>1 · Image</h2>
            <div className="row">
              <button onClick={() => loadImage(() => api.sample(Math.floor(Math.random() * 1000)))} disabled={!!busy}>
                Load sample
              </button>
              <label className="button secondary">
                Upload…
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) loadImage(() => api.upload(f));
                    e.target.value = "";
                  }}
                />
              </label>
            </div>
          </div>

          <div className="card">
            <h2>2 · Ask the agent <span className="muted">(optional)</span></h2>
            <textarea
              placeholder="Anything it should know, e.g. “nuclei often touch” or “ignore small debris”"
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              rows={2}
            />
            <button onClick={askAgent} disabled={!image || !!busy}>
              {busy === "agent" ? "Agent is working…" : "Propose parameters"}
            </button>

            {agent && (
              <div className="proposal">
                <h3>Proposal</h3>
                <ParamDiff current={params} proposed={agent.proposal.params} />
                <p>{agent.proposal.rationale}</p>
                <p className="muted">Expected about {agent.proposal.expected_object_count} nuclei.</p>
                {agent.proposal.check_by_eye.length > 0 && (
                  <>
                    <strong>Check by eye</strong>
                    <ul>{agent.proposal.check_by_eye.map((c) => <li key={c}>{c}</li>)}</ul>
                  </>
                )}
                <details>
                  <summary>{agent.trace.length} tool calls · {agent.trials.length} trials</summary>
                  <table>
                    <thead><tr><th>#</th><th>method</th><th>σ</th><th>objects</th><th>merged?</th><th>CV</th></tr></thead>
                    <tbody>
                      {agent.trials.map((t, i) => (
                        <tr key={i}>
                          <td>{i + 1}</td><td>{t.params.method}</td><td>{t.params.sigma}</td>
                          <td>{t.metrics.object_count}</td><td>{t.metrics.suspected_merged}</td><td>{t.metrics.area_cv}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <ol className="trace">
                    {agent.trace.map((t, i) => (
                      <li key={i} className={t.is_error ? "error" : ""}>
                        <code>{t.tool}({Object.keys(t.input).length ? JSON.stringify(t.input) : ""})</code>
                        <pre>{t.output}</pre>
                      </li>
                    ))}
                  </ol>
                </details>
                <div className="row">
                  <button onClick={applyProposal}>Apply</button>
                  <button className="secondary" onClick={() => setAgent(null)}>Dismiss</button>
                </div>
              </div>
            )}
          </div>

          <div className="card">
            <h2>3 · Parameters</h2>
            {params && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  segment(params);
                }}
              >
                <label>
                  Method
                  <select value={params.method} onChange={(e) => set("method", e.target.value as Method)}>
                    <option value="otsu">Otsu (global threshold)</option>
                    <option value="local">Local threshold</option>
                    <option value="watershed">Watershed (splits touching)</option>
                  </select>
                </label>
                {FIELDS.filter((f) => !f.only || f.only === params.method).map((f) => (
                  <label key={f.key}>
                    {f.label} <span className="muted">{f.hint}</span>
                    <input
                      type="number"
                      step={f.step}
                      value={params[f.key]}
                      onChange={(e) => set(f.key, Number(e.target.value))}
                    />
                  </label>
                ))}
                <button type="submit" disabled={!image || !!busy}>
                  {busy === "segment" ? "Segmenting…" : "Run segmentation"}
                </button>
              </form>
            )}
          </div>

          {seg && (
            <div className="card">
              <h2>4 · Result</h2>
              <dl className="metrics">
                {METRIC_LABELS.map(([k, label]) => (
                  <div key={k}><dt>{label}</dt><dd>{seg.metrics[k]}</dd></div>
                ))}
              </dl>
              <button className="secondary" onClick={exportCsv}>Export {rows.length} objects (CSV)</button>
            </div>
          )}

          {error && <div className="error-box">{error}</div>}
        </aside>
      </main>
    </div>
  );
}

function ParamDiff({ current, proposed }: { current: SegmentParams | null; proposed: SegmentParams }) {
  return (
    <table className="diff">
      <tbody>
        {(Object.keys(proposed) as (keyof SegmentParams)[]).map((k) => {
          const changed = current && current[k] !== proposed[k];
          return (
            <tr key={k} className={changed ? "changed" : ""}>
              <td>{k}</td>
              <td className="muted">{current ? String(current[k]) : "–"}</td>
              <td>→ {String(proposed[k])}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
