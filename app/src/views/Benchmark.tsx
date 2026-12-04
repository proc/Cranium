import { useEffect, useMemo, useState } from "react";
import { AlertCircle, CheckCircle2, ChevronRight, CircleDashed, FlaskConical, Play, Square, Trash2, X } from "lucide-react";
import { fmtCount, shortName, tagOf } from "../api";
import { isEmbedding, useStore } from "../store";
import { SUITES, suiteById } from "../bench/suites";
import { BenchRun, ModelRun, TestResult, Think, clearRuns, deleteRun, scoresOf, speedOf, startRun, stopRun, testCount, useBench } from "../bench/runner";
import ConfirmButton from "../components/ConfirmButton";
import type { View } from "../App";

const PREFS = "cranium.benchPrefs";
type Prefs = { suites: string[]; think: Think; temperature: number; maxTokens: number };
const DEFAULT_PREFS: Prefs = { suites: ["reasoning", "instruction", "coding", "knowledge", "structured", "tools"], think: "default", temperature: 0, maxTokens: 4096 };

function loadPrefs(): Prefs {
  try {
    return { ...DEFAULT_PREFS, ...JSON.parse(localStorage.getItem(PREFS) ?? "{}") };
  } catch {
    return DEFAULT_PREFS;
  }
}

const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}`);
const fmtMs = (ms: number) => (ms < 1000 ? `${Math.round(ms)} ms` : ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.floor(ms / 60000)}m ${Math.round((ms % 60000) / 1000)}s`);
const fmtRate = (v: number | null) => (v == null ? "–" : v >= 100 ? v.toFixed(0) : v.toFixed(1));
const thinkLabel = (t: Think) => (t === "default" ? "" : t === "on" ? "thinking on" : "thinking off");

export default function Benchmark({ go }: { go: (v: View) => void }) {
  const models = useStore((s) => s.models).filter((m) => !isEmbedding(m));
  const defaultModel = useStore((s) => s.defaultModel);
  const runs = useBench((s) => s.runs);
  const progress = useBench((s) => s.progress);
  const [prefs, setPrefs] = useState<Prefs>(loadPrefs);
  const [picked, setPicked] = useState<string[]>(() => (defaultModel && models.some((m) => m.name === defaultModel) ? [defaultModel] : models.slice(0, 1).map((m) => m.name)));
  const [openRun, setOpenRun] = useState<string | null>(null);
  const [detail, setDetail] = useState<{ result: TestResult; model: string } | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(PREFS, JSON.stringify(prefs));
    } catch {}
  }, [prefs]);

  const running = !!progress;
  const n = picked.length * testCount(prefs.suites);
  const toggle = <T,>(list: T[], v: T) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  const run = () =>
    startRun({ models: picked, suites: SUITES.map((s) => s.id).filter((id) => prefs.suites.includes(id)), think: prefs.think, temperature: prefs.temperature, maxTokens: prefs.maxTokens });

  return (
    <div className="page bench">
      <header className="page-head" data-tauri-drag-region>
        <h1>Benchmark</h1>
        <p className="muted">
          Score your models on reasoning, instruction following, coding, knowledge, structured output, tool use and long context. Every test is graded automatically: answers are checked, code is run
          against test cases, and format rules are verified.
        </p>
      </header>

      {models.length === 0 ? (
        <div className="empty-inline">
          <p className="muted">No chat models yet.</p>
          <button className="btn primary" onClick={() => go("discover")}>
            Find a model
          </button>
        </div>
      ) : (
        <section className="bench-setup">
          <div className="bench-field">
            <div className="bench-label">Models</div>
            <div className="row wrap gap4">
              {models.map((m) => (
                <button key={m.name} className={`chip ${picked.includes(m.name) ? "on" : ""}`} disabled={running} onClick={() => setPicked((p) => toggle(p, m.name))} title={m.name}>
                  {picked.includes(m.name) && <CheckCircle2 size={13} />}
                  {shortName(m.name)}
                  {tagOf(m.name) && <span className="faint">{tagOf(m.name)}</span>}
                </button>
              ))}
            </div>
          </div>

          <div className="bench-field">
            <div className="bench-label">Tests</div>
            <div className="bench-suites">
              {SUITES.map((s) => {
                const on = prefs.suites.includes(s.id);
                return (
                  <button key={s.id} className={`bench-suite ${on ? "on" : ""}`} disabled={running} onClick={() => setPrefs((p) => ({ ...p, suites: toggle(p.suites, s.id) }))}>
                    <div className="row between">
                      <span className="strong">{s.name}</span>
                      <span className="muted small num">{s.tests.length}</span>
                    </div>
                    <span className="muted small">{s.blurb}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="row wrap bench-opts">
            <label className="row gap4 small">
              <span className="muted">Thinking</span>
              <span className="seg">
                {(["default", "off", "on"] as Think[]).map((t) => (
                  <button key={t} className={prefs.think === t ? "on" : ""} disabled={running} onClick={() => setPrefs((p) => ({ ...p, think: t }))}>
                    {t === "default" ? "Model default" : t === "on" ? "On" : "Off"}
                  </button>
                ))}
              </span>
            </label>
            <label className="row gap4 small">
              <span className="muted">Temperature</span>
              <input
                className="sm-select num"
                type="number"
                min={0}
                max={2}
                step={0.1}
                style={{ width: 64 }}
                value={prefs.temperature}
                disabled={running}
                onChange={(e) => setPrefs({ ...prefs, temperature: Math.max(0, Math.min(2, parseFloat(e.target.value) || 0)) })}
              />
            </label>
            <label className="row gap4 small">
              <span className="muted">Max tokens</span>
              <input
                className="sm-select num"
                type="number"
                min={64}
                step={256}
                style={{ width: 84 }}
                value={prefs.maxTokens}
                disabled={running}
                onChange={(e) => setPrefs({ ...prefs, maxTokens: Math.max(64, parseInt(e.target.value) || 64) })}
              />
            </label>
            <div className="grow" />
            {running ? (
              <button className="btn" onClick={stopRun}>
                <Square size={13} /> Stop
              </button>
            ) : (
              <button className="btn primary" disabled={n === 0} onClick={run}>
                <Play size={14} /> Run {n} test{n === 1 ? "" : "s"}
              </button>
            )}
          </div>

          {progress && (
            <div className="bench-progress">
              <div className="row between small">
                <span>
                  <span className="spinner" /> <b>{shortName(progress.model)}</b> · {progress.suite} · {progress.test}
                </span>
                <span className="muted num">
                  {progress.done} / {progress.total}
                </span>
              </div>
              <div className="progress">
                <div style={{ width: `${(progress.done / Math.max(1, progress.total)) * 100}%` }} />
              </div>
              <div className="muted small">You can leave this page; the run keeps going.</div>
            </div>
          )}
        </section>
      )}

      <Leaderboard runs={runs} />

      <div className="row between">
        <h3 className="section-title">Runs</h3>
        {runs.some((r) => r.finished) && (
          <ConfirmButton className="btn ghost sm" icon={<><Trash2 size={13} /> Clear</>} question="Delete all finished runs?" action="Delete" onConfirm={clearRuns} />
        )}
      </div>
      {runs.length === 0 ? (
        <div className="muted small pad0">No runs yet. Pick models and tests above, then press Run.</div>
      ) : (
        <div className="bench-runs">
          {runs.map((r) => (
            <div key={r.id}>
              <RunRow run={r} open={openRun === r.id} onToggle={() => setOpenRun(openRun === r.id ? null : r.id)} />
              {openRun === r.id && <RunDetail run={r} onOpen={(result, model) => setDetail({ result, model })} />}
            </div>
          ))}
        </div>
      )}

      {detail && <ResultDialog result={detail.result} model={detail.model} onClose={() => setDetail(null)} />}
    </div>
  );
}

/** Each model's most recent score per category, across all runs. */
function Leaderboard({ runs }: { runs: BenchRun[] }) {
  const rows = useMemo(() => {
    const by = new Map<string, { results: Map<string, TestResult>; latest: number }>();
    // Oldest first, so later runs overwrite earlier results of the same test.
    for (const r of [...runs].reverse()) {
      for (const m of r.models) {
        const e = by.get(m.model) ?? { results: new Map(), latest: 0 };
        for (const t of m.results) e.results.set(`${t.suite}/${t.test}`, t);
        e.latest = r.started;
        by.set(m.model, e);
      }
    }
    return [...by.entries()]
      .map(([model, e]) => {
        const mr: ModelRun = { model, results: [...e.results.values()] };
        return { model, ...scoresOf(mr), speed: speedOf(mr) };
      })
      .sort((a, b) => (b.overall ?? -1) - (a.overall ?? -1));
  }, [runs]);
  const cols = SUITES.filter((s) => rows.some((r) => r.bySuite[s.id] !== undefined));
  if (!rows.length) return null;

  return (
    <>
      <h3 className="section-title">Leaderboard</h3>
      <div className="bench-scroll">
        <table className="table compact bench-table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="right">Overall</th>
              {cols.map((s) => (
                <th key={s.id} className="right" title={s.name}>
                  {s.short}
                </th>
              ))}
              <th className="right">Gen tok/s</th>
              <th className="right">Prompt tok/s</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.model}>
                <td title={r.model}>
                  <span className="muted num">{i + 1}.</span> {shortName(r.model)}
                  {tagOf(r.model) && <span className="faint small"> {tagOf(r.model)}</span>}
                </td>
                <td className="right">
                  <Score v={r.overall} strong />
                </td>
                {cols.map((s) => (
                  <td key={s.id} className="right">
                    <Score v={r.bySuite[s.id]} />
                  </td>
                ))}
                <td className="right num">{fmtRate(r.speed.genTps)}</td>
                <td className="right num">{fmtRate(r.speed.promptTps)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">Scores are 0–100: the share of each category's tests passed (partial credit for multi-part tests). Overall is the mean of the categories run.</p>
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

function RunRow({ run, open, onToggle }: { run: BenchRun; open: boolean; onToggle: () => void }) {
  const live = run.finished === null;
  const cfg = run.config;
  const suites = cfg.suites.map((s) => suiteById(s)?.name ?? s).join(", ");
  return (
    <div className={`bench-run ${open ? "on" : ""}`}>
      <button className="bench-run-head" onClick={onToggle}>
        <ChevronRight size={15} className="chev" />
        <div className="grow">
          <div className="row gap wrap">
            <span className="strong">{new Date(run.started).toLocaleString()}</span>
            {live && <span className="status muted">running</span>}
            {!live && run.models.some((m) => m.incomplete) && <span className="status muted">stopped</span>}
          </div>
          <div className="muted small ellipsis">
            {suites} · temp {cfg.temperature} · max {fmtCount(cfg.maxTokens)} tokens{thinkLabel(cfg.think) && ` · ${thinkLabel(cfg.think)}`}
            {run.finished && ` · took ${fmtMs(run.finished - run.started)}`}
          </div>
        </div>
        <div className="row gap wrap bench-run-models">
          {run.models.map((m) => (
            <span key={m.model} className="small row gap4" title={m.model}>
              {shortName(m.model)} <Score v={scoresOf(m).overall} />
            </span>
          ))}
        </div>
      </button>
      {!live && (
        <div className="bench-run-del">
          <ConfirmButton title="Delete run" icon={<Trash2 size={14} />} question="Delete this run?" action="Delete" onConfirm={() => deleteRun(run.id)} />
        </div>
      )}
    </div>
  );
}

function RunDetail({ run, onOpen }: { run: BenchRun; onOpen: (r: TestResult, model: string) => void }) {
  return (
    <>
      <div className="bench-detail">
        {run.config.suites.map((sid) => {
          const suite = suiteById(sid);
          if (!suite) return null;
          return (
            <div key={sid} className="bench-scroll">
              <table className="table compact bench-table fixed">
                <thead>
                  <tr>
                    <th>{suite.name}</th>
                    {run.models.map((m) => (
                      <th key={m.model} className="right" title={m.model}>
                        {shortName(m.model)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {suite.tests.map((t) => (
                    <tr key={t.id}>
                      <td>{t.title}</td>
                      {run.models.map((m) => {
                        const r = m.results.find((x) => x.suite === sid && x.test === t.id);
                        return (
                          <td key={m.model} className="right">
                            {r ? (
                              <button className="bench-cell" onClick={() => onOpen(r, m.model)} title={r.notes.join("\n")}>
                                <ResultIcon r={r} />
                                <span className="num">{pct(r.score)}</span>
                                <span className="faint num small">{fmtMs(r.ms)}</span>
                              </button>
                            ) : (
                              <span className="faint">–</span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                  <tr className="bench-total">
                    <td className="strong">Score</td>
                    {run.models.map((m) => (
                      <td key={m.model} className="right">
                        <Score v={scoresOf(m).bySuite[sid]} strong />
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          );
        })}
        <div className="bench-scroll">
          <table className="table compact bench-table fixed">
            <thead>
              <tr>
                <th>Speed</th>
                {run.models.map((m) => (
                  <th key={m.model} className="right" title={m.model}>
                    {shortName(m.model)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["Generation", (m: ModelRun) => `${fmtRate(speedOf(m).genTps)} tok/s`],
                  ["Prompt processing", (m: ModelRun) => `${fmtRate(speedOf(m).promptTps)} tok/s`],
                  ["Tokens generated", (m: ModelRun) => fmtCount(speedOf(m).genTokens)],
                  ["Total time", (m: ModelRun) => fmtMs(speedOf(m).ms)],
                ] as const
              ).map(([label, f]) => (
                <tr key={label}>
                  <td>{label}</td>
                  {run.models.map((m) => (
                    <td key={m.model} className="right num">
                      {f(m)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

function ResultIcon({ r }: { r: TestResult }) {
  if (r.error) return <AlertCircle size={13} className="bad" />;
  if (r.score >= 1) return <CheckCircle2 size={13} className="ok" />;
  if (r.score > 0) return <CircleDashed size={13} className="warn-text" />;
  return <X size={13} className="bad" />;
}

function ResultDialog({ result, model, onClose }: { result: TestResult; model: string; onClose: () => void }) {
  const suite = suiteById(result.suite);
  const test = suite?.tests.find((t) => t.id === result.test);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  const prompt = test?.prompt ?? "";

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={test?.title ?? result.test}>
        <div className="modal-head">
          <FlaskConical size={18} className="accent-text" />
          <div className="grow" style={{ minWidth: 0 }}>
            <h3 className="ellipsis">
              {suite?.name} · {test?.title ?? result.test}
            </h3>
            <div className="muted small">
              {shortName(model)} · score {pct(result.score)} · {fmtMs(result.ms)} · {result.promptTokens} → {result.genTokens} tokens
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
              <li key={i}>{n}</li>
            ))}
          </ul>
          {test?.system && (
            <>
              <div className="req-h">System</div>
              <pre className="codeblock bench-pre">{test.system}</pre>
            </>
          )}
          <div className="req-h">Prompt</div>
          <pre className="codeblock bench-pre">{prompt.length > 4000 ? prompt.slice(0, 1500) + `\n\n…(${fmtCount(prompt.length - 3000)} characters omitted)…\n\n` + prompt.slice(-1500) : prompt}</pre>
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
