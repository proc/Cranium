import { useEffect, useRef, useState } from "react";
import { FolderOpen, MessageSquare, Play, Power, Trash2, X } from "lucide-react";
import type { View } from "../App";
import { Model, ShowInfo, api, fmtBytes, reveal, shortName, sourceOf, tagOf } from "../api";
import { isEmbedding, newChat, refreshModels, useStore } from "../store";
import ModelSettings from "../components/ModelSettings";

export function SourceBadge({ m }: { m: Model }) {
  const s = sourceOf(m);
  const cls = s.remote ? "remote" : s.key;
  return <span className={`src-badge ${cls}`}>{s.label}</span>;
}

export default function Models({ go }: { go: (v: View) => void }) {
  const models = useStore((s) => s.models);
  const [selected, setSelected] = useState<string | null>(null);
  const [q, setQ] = useState("");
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
              {shown.map((m) => (
                <tr key={m.name} className={selected === m.name ? "on" : ""} onClick={() => setSelected(m.name)}>
                  <td>
                    <div className="strong">{shortName(m.name)}</div>
                    <div className="muted small">{m.cranium?.remote_id ?? (m.name.includes("/") ? m.name.split("/").slice(0, -1).join("/") : "local")}</div>
                  </td>
                  <td>
                    <SourceBadge m={m} />
                  </td>
                  <td>{m.details.parameter_size || "–"}</td>
                  <td>
                    <span className="mono small">{tagOf(m.name) ?? m.details.quantization_level}</span>
                  </td>
                  <td>{m.size ? fmtBytes(m.size) : "–"}</td>
                  <td className="right">
                    {!isEmbedding(m) && (
                      <button
                        className="btn sm"
                        onClick={(e) => {
                          e.stopPropagation();
                          newChat(m.name);
                          go("chat");
                        }}
                      >
                        <MessageSquare size={14} /> Chat
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {selected && <ModelPanel key={selected} model={models.find((m) => m.name === selected)} onClose={() => setSelected(null)} go={go} />}
    </div>
  );
}

function ModelPanel({ model, onClose, go }: { model?: Model; onClose: () => void; go: (v: View) => void }) {
  const [info, setInfo] = useState<ShowInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [tab, setTab] = useState<"overview" | "template" | "metadata" | "settings">("overview");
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
        <button className="icon-btn" onClick={onClose}>
          <X size={16} />
        </button>
      </div>
      <div className="row gap wrap">
        {info?.capabilities.map((c) => (
          <span key={c} className="cap">
            {c}
          </span>
        ))}
      </div>
      <div className="tabs">
        {(src.remote ? (["overview"] as const) : (["overview", "settings", "template", "metadata"] as const)).map((t) => (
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
                    ≈ {fmtBytes(info.cranium.plan.weights_bytes + info.cranium.plan.kv_bytes)} of {fmtBytes(info.cranium.memory_budget ?? 0)} model memory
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
            {!src.remote && loaded !== null && (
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
                <dd>{src.label} (started automatically when needed)</dd>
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
            {src.remote ? (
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
      {tab === "settings" && info && <ModelSettings key={model.name} model={model} info={info} mlx={mlx} loaded={loaded} />}
      {tab === "template" && <pre className="codeblock">{info?.template || "(no chat template)"}</pre>}
      {tab === "metadata" && <pre className="codeblock">{JSON.stringify(info?.model_info ?? {}, null, 2)}</pre>}
    </aside>
  );
}
