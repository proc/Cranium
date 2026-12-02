import { useEffect, useRef, useState } from "react";
import { FolderOpen, MessageSquare, Play, Power, Settings, Trash2, X } from "lucide-react";
import type { View } from "../App";
import { Model, ShowInfo, api, fmtBytes, reveal, shortName, sourceOf, tagOf } from "../api";
import { isEmbedding, newChat, refreshModels, useStore } from "../store";
import ModelSettingsDialog from "../components/ModelSettingsDialog";

export function SourceBadge({ m }: { m: Model }) {
  const s = sourceOf(m);
  const cls = s.remote ? "remote" : s.key;
  return <span className={`src-badge ${cls}`}>{s.label}</span>;
}

export default function Models({ go }: { go: (v: View) => void }) {
  const models = useStore((s) => s.models);
  const [selected, setSelected] = useState<string | null>(null);
  const [settingsFor, setSettingsFor] = useState<string | null>(null);
  const [q, setQ] = useState("");
  // Which models are in memory: name → "ready" | "loading" (polled).
  const [running, setRunning] = useState<Record<string, string>>({});
  // Load/unload requests this window has in flight.
  const [pending, setPending] = useState<Record<string, "load" | "unload">>({});
  const [rowError, setRowError] = useState<string | null>(null);

  const refreshRunning = () =>
    api
      .ps()
      .then((ps) => setRunning(Object.fromEntries(ps.map((r) => [r.name, r.state ?? "ready"]))))
      .catch(() => {});
  useEffect(() => {
    refreshRunning();
    const t = setInterval(refreshRunning, 1500);
    return () => clearInterval(t);
  }, []);

  const toggle = async (m: Model) => {
    const unload = running[m.name] === "ready";
    setPending((p) => ({ ...p, [m.name]: unload ? "unload" : "load" }));
    setRowError(null);
    if (!unload) setRunning((r) => ({ ...r, [m.name]: "loading" }));
    try {
      if (unload) await api.unload(m.name);
      else await api.load(m.name);
    } catch (e: any) {
      setRowError(`${shortName(m.name)}: ${e.message}`);
    } finally {
      setPending((p) => {
        const n = { ...p };
        delete n[m.name];
        return n;
      });
      refreshRunning();
    }
  };
  const total = models.reduce((a, m) => a + m.size, 0);

  useEffect(() => {
    refreshModels().catch(() => {});
  }, []);

  const shown = models.filter((m) => m.name.toLowerCase().includes(q.toLowerCase()));

  return (
    <div className="split">
      <div className="page">
        <header className="page-head" data-tauri-drag-region>
          <h1>Models</h1>
          <p className="muted">
            {models.length} models · {fmtBytes(total)} on disk · from Hugging Face, Ollama, LM Studio and connected servers
          </p>
          {models.length > 5 && (
            <div className="search-box">
              <input placeholder="Filter" value={q} onChange={(e) => setQ(e.target.value)} />
            </div>
          )}
        </header>
        {rowError && (
          <div className="banner err row gap">
            <span className="grow">{rowError}</span>
            <button className="icon-btn" onClick={() => setRowError(null)}>
              <X size={14} />
            </button>
          </div>
        )}
        {models.length === 0 ? (
          <div className="empty-inline">
            <p className="muted">No models yet.</p>
            <button className="btn primary" onClick={() => go("discover")}>
              Browse models
            </button>
          </div>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Source</th>
                <th>Params</th>
                <th>Quant</th>
                <th>Size</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {shown.map((m, i) => (
                <tr key={`${m.name}#${i}`} className={`${selected === m.name ? "on" : ""} ${running[m.name] === "ready" ? "loaded" : ""}`} onClick={() => setSelected(m.name)}>
                  <td>
                    <div className="row gap4">
                      <span className="strong">{shortName(m.name)}</span>
                      {running[m.name] === "ready" && pending[m.name] !== "unload" && (
                        <span className="state-chip loaded" title="In memory, ready to answer instantly">
                          <i /> Loaded
                        </span>
                      )}
                      {(running[m.name] === "loading" || pending[m.name] === "load") && (
                        <span className="state-chip loading">
                          <span className="spinner" /> Loading
                        </span>
                      )}
                      {pending[m.name] === "unload" && (
                        <span className="state-chip loading">
                          <span className="spinner" /> Unloading
                        </span>
                      )}
                    </div>
                    <div className="muted small">{m.cranium?.remote_id ?? (m.name.includes("/") ? m.name.split("/").slice(0, -1).join("/") : "local")}</div>
                  </td>
                  <td>
                    <SourceBadge m={m} />
                  </td>
                  <td>{m.details.parameter_size || "–"}</td>
                  <td>
                    <span className="mono small">{tagOf(m.name) ?? m.details.quantization_level}</span>
                  </td>
                  <td className="nowrap">{m.size ? fmtBytes(m.size) : "–"}</td>
                  <td className="right">
                    <div className="row gap4" style={{ justifyContent: "flex-end" }}>
                    {!m.cranium?.remote_id && (
                      <button
                        className="icon-btn"
                        title="Model settings"
                        aria-label={`Settings for ${m.name}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSettingsFor(m.name);
                        }}
                      >
                        <Settings size={15} />
                      </button>
                    )}
                    {!isEmbedding(m) && (
                      <button
                        className="btn sm"
                        title="Start a new chat with this model"
                        onClick={(e) => {
                          e.stopPropagation();
                          newChat(m.name);
                          go("chat");
                        }}
                      >
                        <MessageSquare size={13} /> Chat
                      </button>
                    )}
                    {(!m.cranium?.remote_id || m.cranium.manages_memory) &&
                      (() => {
                        const busy = !!pending[m.name] || running[m.name] === "loading";
                        const loaded = running[m.name] === "ready";
                        return (
                          <button
                            className={`btn sm load-btn ${loaded ? "" : "primary-soft"}`}
                            disabled={busy}
                            title={loaded ? "Free its memory" : "Load into memory now so the first reply is instant"}
                            onClick={(e) => {
                              e.stopPropagation();
                              toggle(m);
                            }}
                          >
                            {busy ? (
                              <>
                                <span className="spinner" /> {pending[m.name] === "unload" ? "Unloading" : "Loading"}
                              </>
                            ) : loaded ? (
                              <>
                                <Power size={13} /> Unload
                              </>
                            ) : (
                              <>
                                <Play size={13} /> Load
                              </>
                            )}
                          </button>
                        );
                      })()}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {selected && (
        <ModelPanel
          key={selected}
          model={models.find((m) => m.name === selected)}
          onClose={() => setSelected(null)}
          onSettings={() => setSettingsFor(selected)}
          go={go}
        />
      )}
      {settingsFor && models.find((m) => m.name === settingsFor) && (
        <ModelSettingsDialog model={models.find((m) => m.name === settingsFor)!} onClose={() => setSettingsFor(null)} />
      )}
    </div>
  );
}

function ModelPanel({ model, onClose, onSettings, go }: { model?: Model; onClose: () => void; onSettings: () => void; go: (v: View) => void }) {
  const [info, setInfo] = useState<ShowInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [tab, setTab] = useState<"overview" | "template" | "metadata">("overview");
  // null = not known yet; drives Preload vs Unload.
  const [loaded, setLoaded] = useState<boolean | null>(null);
  const [busy, setBusy] = useState<"load" | "unload" | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    if (model) api.show(model.name).then(setInfo).catch((e) => setError(e.message));
  }, [model?.name]);

  const refreshLoaded = async () => {
    if (!model) return;
    try {
      const ps = await api.ps();
      if (alive.current) setLoaded(ps.some((r) => r.name === model.name));
    } catch {}
  };

  // Keep the loaded state current (models also unload themselves when idle).
  useEffect(() => {
    alive.current = true;
    setLoaded(null);
    refreshLoaded();
    const t = setInterval(refreshLoaded, 2000);
    return () => {
      alive.current = false;
      clearInterval(t);
    };
  }, [model?.name]);

  if (!model) return null;
  const src = sourceOf(model);
  const managed = !!model.cranium?.manages_memory;
  const imported = src.key === "ollama" || src.key === "lmstudio" || src.key === "omlx";
  const mlx = model.details.format === "mlx";

  const preload = async () => {
    setBusy("load");
    setError(null);
    try {
      await api.load(model.name);
    } catch (e: any) {
      setError(e.message);
    } finally {
      await refreshLoaded();
      setBusy(null);
    }
  };

  const unload = async () => {
    setBusy("unload");
    try {
      await api.unload(model.name);
    } catch (e: any) {
      setError(e.message);
    } finally {
      await refreshLoaded();
      setBusy(null);
    }
  };
  const mi = info?.model_info ?? {};
  const arch = mi["general.architecture"] as string | undefined;
  const get = (k: string) => (arch ? mi[`${arch}.${k}`] : undefined) as number | undefined;

  const del = async () => {
    try {
      await api.remove(model.name);
      await refreshModels();
      onClose();
    } catch (e: any) {
      setError(e.message);
    }
  };

  return (
    <aside className="side-panel wide">
      <div className="side-head">
        <div>
          <h3>{shortName(model.name)}</h3>
          <div className="muted small mono">{model.name}</div>
        </div>
        <div className="row gap4">
          {!src.remote && (
            <button className="icon-btn" title="Model settings" onClick={onSettings}>
              <Settings size={16} />
            </button>
          )}
          <button className="icon-btn" onClick={onClose}>
            <X size={16} />
          </button>
        </div>
      </div>
      <div className="row gap wrap">
        {info?.capabilities.map((c) => (
          <span key={c} className="cap">
            {c}
          </span>
        ))}
      </div>
      <div className="tabs">
        {(src.remote ? (["overview"] as const) : (["overview", "template", "metadata"] as const)).map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>
      {error && <div className="banner err">{error}</div>}
      {tab === "overview" && (
        <>
          <dl className="kv">
            <dt>Architecture</dt>
            <dd>{arch ?? "–"}</dd>
            <dt>Parameters</dt>
            <dd>{model.details.parameter_size || "–"}</dd>
            <dt>Quantisation</dt>
            <dd>{model.details.quantization_level || "–"}</dd>
            <dt>Context length</dt>
            <dd>{info?.cranium.context_length?.toLocaleString() ?? "–"} max</dd>
            {info?.cranium.plan && !loaded && (
              <>
                <dt>When loaded</dt>
                <dd>
                  {info.cranium.plan.reason}
                  <div className="muted small">
                    ≈ {fmtBytes(info.cranium.plan.weights_bytes + info.cranium.plan.kv_bytes)} of {fmtBytes(info.cranium.memory_budget ?? 0)} GPU memory
                  </div>
                </dd>
              </>
            )}
            {get("block_count") !== undefined && (
              <>
                <dt>Layers</dt>
                <dd>{get("block_count")}</dd>
              </>
            )}
            {get("expert_count") !== undefined && (
              <>
                <dt>Experts</dt>
                <dd>
                  {get("expert_count")} ({get("expert_used_count")} active)
                </dd>
              </>
            )}
            <dt>Size</dt>
            <dd>{model.size ? fmtBytes(model.size) : "–"}</dd>
            {(!src.remote || managed) && loaded !== null && (
              <>
                <dt>Status</dt>
                <dd className="row gap4">
                  <i className={`dot ${loaded ? "on" : "off"}`} /> {loaded ? "Loaded in memory" : "Not loaded"}
                </dd>
              </>
            )}
            <dt>Source</dt>
            <dd>
              <SourceBadge m={model} />
            </dd>
            {src.remote ? (
              <>
                <dt>Runs in</dt>
                <dd>{src.label} (started automatically when needed{managed ? "" : "; it loads and unloads models itself"})</dd>
                <dt>Server model id</dt>
                <dd className="mono small">{model.cranium?.remote_id}</dd>
              </>
            ) : (
              <>
                <dt>Runs in</dt>
                <dd>
                  {mlx
                    ? `Cranium's MLX runtime (falls back to ${src.label} if needed)`
                    : src.key === "ollama"
                      ? "Cranium's llama.cpp (falls back to Ollama if needed)"
                      : "Cranium's llama.cpp"}
                </dd>
                <dt>{mlx ? "Folder" : "File"}</dt>
                <dd className="mono small">{info?.cranium.files[0]}</dd>
              </>
            )}
            {info?.license && (
              <>
                <dt>License</dt>
                <dd>{info.license}</dd>
              </>
            )}
          </dl>
          <div className="row gap wrap">
            {!isEmbedding(model) && (
              <button
                className="btn primary sm"
                onClick={() => {
                  newChat(model.name);
                  go("chat");
                }}
              >
                <MessageSquare size={14} /> Chat
              </button>
            )}
            {src.remote && !managed ? (
              <button className="btn sm" onClick={() => api.load(model.name).catch((e) => setError(e.message))}>
                <Play size={14} /> Start server
              </button>
            ) : busy === "load" ? (
              <button className="btn sm" disabled>
                <span className="spinner" /> Loading…
              </button>
            ) : busy === "unload" ? (
              <button className="btn sm" disabled>
                <span className="spinner" /> Unloading…
              </button>
            ) : loaded === false ? (
              <button className="btn sm" onClick={preload}>
                <Play size={14} /> Preload
              </button>
            ) : loaded === true ? (
              <button className="btn sm" onClick={unload}>
                <Power size={14} /> Unload
              </button>
            ) : null}
            {info?.cranium.files[0] && (
              // An MLX model is a folder: open it; a GGUF is a file: open its folder.
              <button className="btn sm" onClick={() => reveal(mlx ? info.cranium.files[0] : info.cranium.files[0].replace(/\/[^/]+$/, ""))}>
                <FolderOpen size={14} /> Show files
              </button>
            )}
          </div>
          <div className="danger-zone">
            {src.remote ? (
              <span className="muted small">This model is managed by {src.label}.</span>
            ) : confirm ? (
              <div className="row gap wrap">
                <span className="small">
                  {imported
                    ? `Hide ${shortName(model.name)} from Cranium? Its files stay in ${src.label}.`
                    : `Delete ${shortName(model.name)} and free ${fmtBytes(model.size)}?`}
                </span>
                <button className="btn danger sm" onClick={del}>
                  {imported ? "Hide" : "Delete"}
                </button>
                <button className="btn ghost sm" onClick={() => setConfirm(false)}>
                  Cancel
                </button>
              </div>
            ) : (
              <button className="btn ghost sm danger-text" onClick={() => setConfirm(true)}>
                <Trash2 size={14} /> {imported ? "Remove from Cranium" : "Delete model"}
              </button>
            )}
          </div>
        </>
      )}
      {tab === "template" && <pre className="codeblock">{info?.template || "(no chat template)"}</pre>}
      {tab === "metadata" && <pre className="codeblock">{JSON.stringify(info?.model_info ?? {}, null, 2)}</pre>}
    </aside>
  );
}
