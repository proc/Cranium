import { useEffect, useMemo, useState } from "react";
import { AlertCircle, Check, ChevronDown, ChevronRight, FlaskConical, Play, Square, Trash2, X } from "lucide-react";
import { api, fmtCount, shortName, tagOf } from "../api";
import { isEmbedding, useStore } from "../store";
import { BENCHMARKS, benchmarkById } from "../bench/datasets";
import { BenchRun, Result, deleteRun, loadRuns, scoresOf, speedOf, startRun, stopRun, useBench } from "../bench/runner";
import ConfirmButton from "../components/ConfirmButton";
import type { View } from "../App";

const PREFS = "cranium.benchPrefs.v2";
type Prefs = { model: string; batch: number; think: boolean; selected: string[]; counts: Record<string, number> };
const BATCHES = [1, 2, 4, 8, 16, 32];

function loadPrefs(): Prefs {
  const d: Prefs = { model: "", batch: 4, think: false, selected: [], counts: {} };
  try {
    return { ...d, ...JSON.parse(localStorage.getItem(PREFS) ?? "{}") };
  } catch {
    return d;
  }
}

const pct = (v: number | null | undefined) => (v == null ? "–" : `${(v * 100).toFixed(1).replace(/\.0$/, "")}`);
const fmtMs = (ms: number) =>
  ms < 1000 ? `${Math.round(ms)} ms` : ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : ms < 3600000 ? `${Math.floor(ms / 60000)}m ${Math.round((ms % 60000) / 1000)}s` : `${Math.floor(ms / 3600000)}h ${Math.round((ms % 3600000) / 60000)}m`;
const fmtRate = (v: number | null) => (v == null ? "–" : v >= 100 ? v.toFixed(0) : v.toFixed(1));

export default function Benchmark({ go }: { go: (v: View) => void }) {
  const models = useStore((s) => s.models).filter((m) => !isEmbedding(m));
  const defaultModel = useStore((s) => s.defaultModel);
  const runs = useBench((s) => s.runs);
  const progress = useBench((s) => s.progress);
  const [prefs, setPrefs] = useState<Prefs>(loadPrefs);
  const [loaded, setLoaded] = useState<string[]>([]);
  const [open, setOpen] = useState<string | null>(null);
  const [detail, setDetail] = useState<Result | null>(null);
  const running = !!progress;

  useEffect(() => {
    loadRuns();
    api
      .ps()
      .then((r) => setLoaded(r.map((m) => m.name)))
      .catch(() => {});
  }, []);
  useEffect(() => {
    try {
      localStorage.setItem(PREFS, JSON.stringify(prefs));
    } catch {}
  }, [prefs]);

  const model = models.some((m) => m.name === prefs.model) ? prefs.model : "";
  useEffect(() => {
    if (model || !models.length) return;
    const pick = loaded.find((n) => models.some((m) => m.name === n)) ?? (defaultModel && models.some((m) => m.name === defaultModel) ? defaultModel : "");
    if (pick) setPrefs((p) => ({ ...p, model: pick }));
  }, [model, loaded, models.length, defaultModel]);

  const countOf = (id: string) => prefs.counts[id] ?? benchmarkById(id)!.defaultN;
  const selected = BENCHMARKS.filter((b) => prefs.selected.includes(b.id));
  const questions = selected.reduce((a, b) => {
    const n = countOf(b.id);
    return a + (n > 0 ? Math.min(n, b.total ?? n) : (b.total ?? 0));
  }, 0);

  const toggle = (id: string) => setPrefs((p) => ({ ...p, selected: p.selected.includes(id) ? p.selected.filter((x) => x !== id) : [...p.selected, id] }));
  const run = () => startRun({ model, batch: prefs.batch, think: prefs.think, benches: selected.map((b) => ({ id: b.id, n: countOf(b.id) })) });

  const isLoaded = (n: string) => loaded.includes(n);
  const label = (n: string) => `${shortName(n)}${tagOf(n) ? ` · ${tagOf(n)}` : ""}`;

  return (
    <div className="page bench">
      <header className="page-head" data-tauri-drag-region>
        <h1>Benchmark</h1>
        <p className="muted">Measure a model on standard benchmarks. Questions come from Hugging Face datasets and are cached after the first run; code answers are run with Python to check them.</p>
      </header>

      {models.length === 0 ? (
        <div className="empty-inline">
          <p className="muted">No chat models yet.</p>
          <button className="btn primary" onClick={() => go("discover")}>
            Find a model
          </button>
        </div>
      ) : (
        <section className="bs-card">
          <div className="bs-row">
            <div className="bs-label">
              <div className="bs-title">Model</div>
              <div className="muted small">Loaded models are listed first</div>
            </div>
            <div className="bs-select">
              <select value={model} disabled={running} onChange={(e) => setPrefs((p) => ({ ...p, model: e.target.value }))}>
                <option value="" disabled>
                  Select a model…
                </option>
                {loaded.length > 0 && (
                  <optgroup label="Loaded">
                    {models
                      .filter((m) => isLoaded(m.name))
                      .map((m) => (
                        <option key={m.name} value={m.name}>
                          {label(m.name)}
                        </option>
                      ))}
                  </optgroup>
                )}
                <optgroup label={loaded.length ? "Not loaded" : "Models"}>
                  {models
                    .filter((m) => !isLoaded(m.name))
                    .map((m) => (
                      <option key={m.name} value={m.name}>
                        {label(m.name)}
                      </option>
                    ))}
                </optgroup>
              </select>
              <ChevronDown size={15} className="bs-select-icon" />
            </div>
          </div>

          <div className="bs-row">
            <div className="bs-label">
              <div className="bs-title">Batch size</div>
              <div className="muted small">Higher batches finish faster but use more memory</div>
            </div>
            <div className="bs-seg" role="radiogroup" aria-label="Batch size">
              {BATCHES.map((n) => (
                <button key={n} role="radio" aria-checked={prefs.batch === n} className={prefs.batch === n ? "on" : ""} disabled={running} onClick={() => setPrefs((p) => ({ ...p, batch: n }))}>
                  {n}
                </button>
              ))}
            </div>
          </div>

          <div className="bs-row">
            <div className="bs-label">
              <div className="bs-title">Extended thinking</div>
              <div className="muted small">Enable per-question reasoning traces (slower)</div>
            </div>
            <button
              role="switch"
              aria-label="Extended thinking"
              aria-checked={prefs.think}
              className={`ms-switch bs-switch ${prefs.think ? "on" : ""}`}
              disabled={running}
              onClick={() => setPrefs((p) => ({ ...p, think: !p.think }))}
            />
          </div>

          <div className="bs-head">
            <span className="bs-title">Benchmarks</span>
            <span className="muted small">Tap to select. 0 = full dataset.</span>
          </div>
          <div className="bs-grid">
            {BENCHMARKS.map((b) => {
              const on = prefs.selected.includes(b.id);
              return (
                <div
                  key={b.id}
                  role="checkbox"
                  aria-checked={on}
                  aria-label={`${b.name} (${b.category})`}
                  tabIndex={0}
                  className={`bs-bench ${on ? "on" : ""} ${running ? "disabled" : ""}`}
                  onClick={() => !running && toggle(b.id)}
                  onKeyDown={(e) => {
                    if ((e.key === " " || e.key === "Enter") && !running && e.target === e.currentTarget) {
                      e.preventDefault();
                      toggle(b.id);
                    }
                  }}
                  title={b.about}
                >
                  <span className="bs-check">{on && <Check size={13} strokeWidth={3} />}</span>
                  <div className="grow" style={{ minWidth: 0 }}>
                    <div className="bs-name">{b.name}</div>
                    <div className="bs-cat">{b.category}</div>
                  </div>
                  {on && (
                    <label className="bs-count" onClick={(e) => e.stopPropagation()} title={`Questions to run (0 = all${b.total ? ` ${b.total.toLocaleString()}` : ""})`}>
                      <input
                        type="number"
                        min={0}
                        aria-label={`${b.name} questions`}
                        value={countOf(b.id)}
                        disabled={running}
                        onChange={(e) => {
                          const v = Math.max(0, parseInt(e.target.value) || 0);
                          setPrefs((p) => ({ ...p, counts: { ...p.counts, [b.id]: v } }));
                        }}
                      />
                      {b.total && <span className="faint small">/ {fmtCount(b.total)}</span>}
                    </label>
                  )}
                </div>
              );
            })}
          </div>

          <div className="bs-foot">
            {progress ? (
              <div className="grow bs-progress">
                <div className="row between small">
                  <span>
                    <span className="spinner" /> <b>{progress.bench}</b>
                    <span className="muted">
                      {" "}
                      · benchmark {progress.overall[0] + 1} of {progress.overall[1]}
                      {progress.status ? ` · ${progress.status}` : ""}
                    </span>
                  </span>
                  {progress.total > 0 && (
                    <span className="muted num">
                      {progress.done} / {progress.total}
                    </span>
                  )}
                </div>
                <div className={`progress ${progress.total ? "" : "indeterminate"}`}>
                  <div style={{ width: progress.total ? `${(progress.done / progress.total) * 100}%` : undefined }} />
                </div>
              </div>
            ) : (
              <span className="muted small grow">
                {selected.length ? `${selected.length} benchmark${selected.length === 1 ? "" : "s"} · ${questions.toLocaleString()} questions` : "Select one or more benchmarks."}
              </span>
            )}
            {running ? (
              <button className="btn" onClick={stopRun}>
                <Square size={13} /> Stop
              </button>
            ) : (
              <button className="btn primary" disabled={!model || !selected.length} onClick={run}>
                <Play size={14} /> Run benchmark
              </button>
            )}
          </div>
        </section>
      )}

      <Leaderboard runs={runs} />

      <h3 className="section-title">Runs</h3>
      {runs.length === 0 ? (
        <div className="muted small pad0">No runs yet.</div>
      ) : (
        <div className="bench-runs">
          {runs.map((r) => (
            <RunCard key={r.id} run={r} open={open === r.id} onToggle={() => setOpen(open === r.id ? null : r.id)} onOpen={setDetail} />
          ))}
        </div>
      )}
      {detail && <ResultDialog result={detail} onClose={() => setDetail(null)} />}
    </div>
  );
}

/** Each model's latest score on each benchmark. */
function Leaderboard({ runs }: { runs: BenchRun[] }) {
  const { rows, cols } = useMemo(() => {
    const by = new Map<string, Map<string, { score: number; n: number; think: boolean }>>();
    for (const r of [...runs].sort((a, b) => a.started - b.started)) {
      const s = scoresOf(r.results).by;
      const m = by.get(r.config.model) ?? new Map();
      for (const [b, e] of Object.entries(s)) m.set(b, { score: e.score, n: e.n, think: r.config.think });
      by.set(r.config.model, m);
    }
    const cols = BENCHMARKS.filter((b) => [...by.values()].some((m) => m.has(b.id)));
    const rows = [...by.entries()]
      .filter(([, m]) => m.size)
      .map(([model, m]) => {
        const vals = [...m.values()].map((e) => e.score);
        return { model, m, avg: vals.reduce((a, b) => a + b, 0) / vals.length };
      })
      .sort((a, b) => b.avg - a.avg);
    return { rows, cols };
  }, [runs]);
  if (!rows.length) return null;
  return (
    <>
      <h3 className="section-title">Leaderboard</h3>
      <div className="bench-scroll">
        <table className="table compact bench-table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="right">Average</th>
              {cols.map((b) => (
                <th key={b.id} className="right" title={b.about}>
                  {b.name.replace(/ \(.*\)$/, "")}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.model}>
                <td title={r.model}>
                  {shortName(r.model)}
                  {tagOf(r.model) && <span className="faint small"> {tagOf(r.model)}</span>}
                </td>
                <td className="right">
                  <Score v={r.avg} strong />
                </td>
                {cols.map((b) => {
                  const e = r.m.get(b.id);
                  return (
                    <td key={b.id} className="right" title={e ? `${e.n} questions${e.think ? " · extended thinking" : ""}` : undefined}>
                      <Score v={e?.score} />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">Accuracy in percent, from each model's most recent run of each benchmark. Hover a score to see how many questions it's based on.</p>
    </>
  );
}

function Score({ v, strong }: { v: number | null | undefined; strong?: boolean }) {
  if (v == null) return <span className="faint">–</span>;
  const tone = v >= 0.8 ? "good" : v >= 0.5 ? "mid" : "low";
  return (
    <span className={`bench-score ${tone} ${strong ? "strong" : ""}`}>
      <span className="bench-meter">
        <i style={{ width: `${v * 100}%` }} />
      </span>
      <span className="num">{pct(v)}</span>
    </span>
  );
}

function RunCard({ run, open, onToggle, onOpen }: { run: BenchRun; open: boolean; onToggle: () => void; onOpen: (r: Result) => void }) {
  const live = run.finished === null;
  const { by, overall } = scoresOf(run.results);
  const speed = speedOf(run.results);
  return (
    <div className={`bench-run ${open ? "on" : ""}`}>
      <button className="bench-run-head" onClick={onToggle}>
        <ChevronRight size={15} className="chev" />
        <div className="grow" style={{ minWidth: 0 }}>
          <div className="row gap wrap">
            <span className="strong" title={run.config.model}>
              {shortName(run.config.model)}
            </span>
            {tagOf(run.config.model) && <span className="faint small">{tagOf(run.config.model)}</span>}
            {live && <span className="status muted">running</span>}
            {run.stopped && <span className="status muted">stopped</span>}
          </div>
          <div className="muted small ellipsis">
            {new Date(run.started).toLocaleString()} · {run.config.benches.map((b) => benchmarkById(b.id)?.name ?? b.id).join(", ")}
            {run.config.think ? " · extended thinking" : ""} · batch {run.config.batch}
            {run.finished && ` · took ${fmtMs(run.finished - run.started)}`}
          </div>
        </div>
        <Score v={overall} strong />
      </button>
      {!live && (
        <div className="bench-run-del">
          <ConfirmButton title="Delete run" icon={<Trash2 size={14} />} question="Delete this run?" action="Delete" onConfirm={() => deleteRun(run.id)} />
        </div>
      )}
      {open && (
        <div className="bench-run-body">
          <div className="bench-scroll">
            <table className="table compact bench-table">
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th className="right">Accuracy</th>
                  <th className="right">Correct</th>
                  <th>Questions</th>
                </tr>
              </thead>
              <tbody>
                {run.config.benches.map(({ id }) => {
                  const b = benchmarkById(id);
                  const e = by[id];
                  const rs = run.results.filter((r) => r.bench === id);
                  const err = run.failed?.[id];
                  return (
                    <tr key={id}>
                      <td title={b?.about}>{b?.name ?? id}</td>
                      <td className="right">
                        {err ? (
                          <span className="status bad">
                            <AlertCircle size={13} /> failed
                          </span>
                        ) : (
                          <Score v={e?.score} />
                        )}
                      </td>
                      <td className="right num">{e ? `${+(e.score * e.n).toFixed(1)} / ${e.n}` : "–"}</td>
                      <td className="bench-dots-cell">
                        {err ? (
                          <span className="small err">{err}</span>
                        ) : (
                          <div className="bench-dots">
                            {rs.map((r) => (
                              <button
                                key={r.item}
                                className={`bench-dot ${r.error ? "err" : r.score >= 1 ? "ok" : r.score > 0 ? "part" : "bad"}`}
                                title={`${r.item}: ${r.error ?? r.notes[0] ?? ""}`}
                                aria-label={`${b?.name} ${r.item}: ${r.score >= 1 ? "correct" : "wrong"}`}
                                onClick={() => onOpen(r)}
                              />
                            ))}
                          </div>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="muted small bench-speed">
            Generation {fmtRate(speed.genTps)} tok/s per request · prompt processing {fmtRate(speed.promptTps)} tok/s · {fmtCount(speed.genTokens)} tokens generated. Green squares are correct, red wrong;
            click one to see the question and reply.
          </div>
        </div>
      )}
    </div>
  );
}

function ResultDialog({ result, onClose }: { result: Result; onClose: () => void }) {
  const b = benchmarkById(result.bench);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={`${b?.name} ${result.item}`}>
        <div className="modal-head">
          <FlaskConical size={18} className="accent-text" />
          <div className="grow" style={{ minWidth: 0 }}>
            <h3 className="ellipsis">
              {b?.name ?? result.bench} · {result.item}
            </h3>
            <div className="muted small">
              {result.error ? "failed" : result.score >= 1 ? "correct" : result.score > 0 ? `partly correct (${pct(result.score)}%)` : "wrong"} · {fmtMs(result.ms)} · {result.promptTokens} →{" "}
              {result.genTokens} tokens
            </div>
          </div>
          <button className="icon-btn" onClick={onClose} title="Close">
            <X size={16} />
          </button>
        </div>
        <div className="modal-body req-body">
          <div className="req-h">Grading</div>
          <ul className="bench-notes">
            {result.error && <li className="bad">{result.error}</li>}
            {result.notes.map((n, i) => (
              <li key={i}>
                <pre className="bench-note">{n}</pre>
              </li>
            ))}
          </ul>
          <div className="req-h">Prompt</div>
          <pre className="codeblock bench-pre">{result.prompt}</pre>
          {result.thinking && (
            <details className="req-reasoning">
              <summary>Thinking</summary>
              <pre className="codeblock bench-pre">{result.thinking}</pre>
            </details>
          )}
          {result.toolCalls && (
            <>
              <div className="req-h">Tool calls</div>
              <pre className="codeblock bench-pre">{result.toolCalls.map((c) => `${c.name}(${JSON.stringify(c.args)})`).join("\n")}</pre>
            </>
          )}
          <div className="req-h">Reply</div>
          <pre className="codeblock bench-pre">{result.content || "(empty)"}</pre>
          <div style={{ height: 16 }} />
        </div>
      </div>
    </div>
  );
}
