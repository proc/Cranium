import { useEffect, useMemo, useState } from "react";
import { AlertCircle, CheckCircle2, CircleSlash, RotateCcw } from "lucide-react";
import { StatsSnapshot, api, fmtCount, fmtDuration, shortName } from "../api";
import TimeChart, { Point } from "../components/TimeChart";
import RequestDialog from "../components/RequestDialog";

const MIN_WINDOW = 5 * 60;
const MAX_WINDOW = 30 * 60;

export default function Stats() {
  const [s, setS] = useState<StatsSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<number | null>(null);

  useEffect(() => {
    let alive = true;
    const tick = () =>
      api
        .stats()
        .then((x) => alive && (setS(x), setError(null)))
        .catch((e) => alive && setError(e.message));
    tick();
    const t = setInterval(tick, 1000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  // Dense last-30-minute series (empty buckets as zero so time reads correctly).
  const series = useMemo(() => {
    if (!s) return { tok: [] as Point[], req: [] as Point[] };
    const step = s.bucket_secs;
    const now = Math.floor(Date.now() / 1000 / step) * step;
    const by = new Map(s.timeline.map((b) => [b.t, b]));
    // Show as much history as exists: 5 minutes at first, growing to 30.
    const windowSecs = Math.min(MAX_WINDOW, Math.max(MIN_WINDOW, Math.ceil(s.uptime_secs / 60) * 60));
    const tok: Point[] = [];
    const req: Point[] = [];
    for (let t = now - windowSecs + step; t <= now; t += step) {
      const b = by.get(t);
      tok.push({ t, v: b ? b.gen_tokens / step : 0, extra: b ? `${fmtCount(b.gen_tokens)} tokens` : undefined });
      req.push({ t, v: b?.requests ?? 0, extra: b && b.errors ? `${b.errors} failed` : undefined });
    }
    return { tok, req };
  }, [s]);

  if (!s) return <div className="page">{error ? <div className="banner err">{error}</div> : <div className="muted pad">Loading…</div>}</div>;
  const t = s.totals;
  const fmtMs = (ms: number | null) => (ms == null ? "–" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`);
  const fmtRate = (v: number | null) => (v == null ? "–" : v >= 100 ? v.toFixed(0) : v.toFixed(1));

  return (
    <div className="page">
      <header className="page-head" data-tauri-drag-region>
        <div className="row between">
          <h1>Stats</h1>
          <button className="btn ghost sm" onClick={() => api.resetStats()}>
            <RotateCcw size={13} /> Reset
          </button>
        </div>
        <p className="muted">Every request through Cranium's API — the app, Ollama clients and OpenAI clients. Up {fmtDuration(s.uptime_secs)}.</p>
      </header>

      <div className="tiles">
        <Tile label="In flight" value={String(s.inflight.length)} sub={phaseSummary(s.inflight)} />
        <Tile label="Requests" value={fmtCount(t.requests)} sub={`${fmtCount(t.ok)} ok · ${t.errors} failed · ${t.cancelled} cancelled`} />
        <Tile label="Tokens generated" value={fmtCount(t.gen_tokens)} sub={`${fmtCount(t.prompt_tokens)} prompt tokens`} />
        <Tile label="Generation speed" value={fmtRate(t.tok_per_sec)} unit="tok/s" sub="token-weighted average" />
        <Tile label="Time to first token" value={fmtMs(t.avg_ttft_ms)} sub="average" />
        <Tile label="Latency" value={fmtMs(t.p50_latency_ms)} sub={`p50 · p95 ${fmtMs(t.p95_latency_ms)}`} />
      </div>

      <div className="charts">
        <TimeChart title={`Throughput · generated tokens per second (last ${windowLabel(s.uptime_secs)})`} points={series.tok} kind="line" format={(v) => fmtRate(v)} />
        <TimeChart title={`Requests per 10 seconds (last ${windowLabel(s.uptime_secs)})`} points={series.req} kind="bar" format={(v) => String(Math.round(v))} />
      </div>

      <h3 className="section-title">In flight</h3>
      {s.inflight.length === 0 ? (
        <div className="muted small pad0">Nothing running right now.</div>
      ) : (
        <table className="table compact">
          <thead>
            <tr>
              <th>#</th>
              <th>Model</th>
              <th>Endpoint</th>
              <th>Phase</th>
              <th className="right">Elapsed</th>
              <th className="right">Tokens</th>
              <th className="right">tok/s</th>
            </tr>
          </thead>
          <tbody>
            {s.inflight.map((f) => (
              <tr key={f.id} onClick={() => setOpen(f.id)} title="Show the prompt and reply">
                <td className="muted num">{f.id}</td>
                <td title={f.model}>{shortName(f.model)}</td>
                <td className="mono small">{f.endpoint}</td>
                <td>
                  <span className="row gap4">
                    <i className={`live-dot ${f.phase === "generating" ? "" : "idle"}`} />
                    {f.phase === "loading"
                      ? "loading model"
                      : f.phase === "queued"
                        ? "queued"
                        : f.phase === "processing"
                          ? f.progress_pct != null && (f.prompt_tokens ?? 0) >= 1024
                            ? `prompt ${Math.floor(f.progress_pct)}%`
                            : "reading prompt"
                          : "generating"}
                  </span>
                  {f.phase === "processing" && f.progress_pct != null && (f.prompt_tokens ?? 0) >= 1024 && (
                    <div className="progress mini">
                      <div style={{ width: `${f.progress_pct}%` }} />
                    </div>
                  )}
                </td>
                <td className="right num">{fmtMs(f.elapsed_ms)}</td>
                <td className="right num">{f.gen_tokens}</td>
                <td className="right num">{fmtRate(f.tok_per_sec)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <h3 className="section-title">By model</h3>
      {s.models.length === 0 ? (
        <div className="muted small pad0">No requests yet. Send a message in Chat or point a client at the API.</div>
      ) : (
        <table className="table compact">
          <thead>
            <tr>
              <th>Model</th>
              <th className="right">Requests</th>
              <th className="right">Failed</th>
              <th className="right">Prompt tok</th>
              <th className="right">Generated tok</th>
              <th className="right">tok/s</th>
              <th className="right">TTFT</th>
            </tr>
          </thead>
          <tbody>
            {s.models.map((m) => (
              <tr key={m.name}>
                <td title={m.name}>
                  {m.inflight > 0 && <i className="live-dot" />}
                  {shortName(m.name)}
                </td>
                <td className="right num">{m.requests}</td>
                <td className="right num">{m.errors || "–"}</td>
                <td className="right num">{fmtCount(m.prompt_tokens)}</td>
                <td className="right num">{fmtCount(m.gen_tokens)}</td>
                <td className="right num">{fmtRate(m.tok_per_sec)}</td>
                <td className="right num">{fmtMs(m.avg_ttft_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <h3 className="section-title">By endpoint</h3>
      <table className="table compact">
        <thead>
          <tr>
            <th>Endpoint</th>
            <th className="right">Requests</th>
            <th className="right">Failed</th>
            <th className="right">Generated tok</th>
            <th className="right">tok/s</th>
          </tr>
        </thead>
        <tbody>
          {s.endpoints.map((e) => (
            <tr key={e.name}>
              <td className="mono small">{e.name}</td>
              <td className="right num">{e.requests}</td>
              <td className="right num">{e.errors || "–"}</td>
              <td className="right num">{fmtCount(e.gen_tokens)}</td>
              <td className="right num">{fmtRate(e.tok_per_sec)}</td>
            </tr>
          ))}
          {s.endpoints.length === 0 && (
            <tr>
              <td colSpan={5} className="muted small">
                No requests yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>

      <h3 className="section-title">Recent requests</h3>
      <table className="table compact">
        <thead>
          <tr>
            <th>Time</th>
            <th>Status</th>
            <th>Model</th>
            <th>Client</th>
            <th>Endpoint</th>
            <th className="right">Duration</th>
            <th className="right">TTFT</th>
            <th className="right">Tokens in → out</th>
            <th className="right">tok/s</th>
          </tr>
        </thead>
        <tbody>
          {s.recent.map((r) => (
            <tr key={r.id} title={r.error ?? "Show the prompt and reply"} onClick={() => setOpen(r.id)}>
              <td className="muted num">{new Date(r.started_at).toLocaleTimeString()}</td>
              <td>
                <StatusLabel status={r.status} />
              </td>
              <td title={r.model}>{shortName(r.model)}</td>
              <td className={r.client ? "" : "muted"}>{r.client ?? "local"}</td>
              <td className="mono small">{r.endpoint}</td>
              <td className="right num">{fmtMs(r.duration_ms)}</td>
              <td className="right num">{fmtMs(r.ttft_ms)}</td>
              <td className="right num">
                {r.prompt_tokens} → {r.gen_tokens}
              </td>
              <td className="right num">{fmtRate(r.tok_per_sec)}</td>
            </tr>
          ))}
          {s.recent.length === 0 && (
            <tr>
              <td colSpan={9} className="muted small">
                No requests yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      <p className="muted small">
        Click a request to see its prompt and reply (kept in memory for the last 50). Prometheus metrics: <code>/metrics</code> · JSON:{" "}
        <code>/api/stats</code>. Statistics reset when Cranium restarts.
      </p>
      {open !== null && <RequestDialog id={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

/** "2 generating · 1 reading prompt" — only phases that are happening. */
function phaseSummary(inflight: StatsSnapshot["inflight"]) {
  if (!inflight.length) return "idle";
  const n = (p: string) => inflight.filter((f) => f.phase === p).length;
  const parts = [
    [n("generating"), "generating", "generating"],
    [n("processing"), "reading prompt", "reading prompts"],
    [n("queued"), "queued", "queued"],
    [n("loading"), "waiting for model load", "waiting for model load"],
  ] as const;
  return parts
    .filter(([c]) => c > 0)
    .map(([c, one, many]) => `${c} ${c === 1 ? one : many}`)
    .join(" · ");
}

function windowLabel(uptime: number) {
  return `${Math.min(MAX_WINDOW, Math.max(MIN_WINDOW, Math.ceil(uptime / 60) * 60)) / 60} min`;
}

function Tile({ label, value, unit, sub }: { label: string; value: string; unit?: string; sub?: string }) {
  return (
    <div className="tile">
      <div className="muted small">{label}</div>
      <div className="tile-value num">
        {value}
        {unit && <span className="tile-unit"> {unit}</span>}
      </div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}

/** Status is never color alone: icon + word. */
function StatusLabel({ status }: { status: "ok" | "error" | "cancelled" }) {
  if (status === "ok")
    return (
      <span className="status ok">
        <CheckCircle2 size={13} /> ok
      </span>
    );
  if (status === "error")
    return (
      <span className="status bad">
        <AlertCircle size={13} /> failed
      </span>
    );
  return (
    <span className="status muted">
      <CircleSlash size={13} /> cancelled
    </span>
  );
}
