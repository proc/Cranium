import { useEffect, useState } from "react";
import { FolderOpen, Play, Plus, RefreshCw, Trash2 } from "lucide-react";
import { Config, ImportSource, ServerCfg, ServerStatus, api, reveal } from "../api";
import { refreshModels } from "../store";

/** Settings → Model sources: other apps' model folders and connected servers. */
export default function Sources() {
  const [imports, setImports] = useState<ImportSource[] | null>(null);
  const [servers, setServers] = useState<ServerStatus[]>([]);
  const [autodetect, setAutodetect] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);

  const load = async () => {
    const [src, cfg] = await Promise.all([api.sources(), api.config()]);
    setImports(src.imports);
    setServers(src.servers);
    setAutodetect(cfg.autodetect_servers);
  };

  useEffect(() => {
    load().catch((e) => setMsg(e.message));
  }, []);

  /** Save just the source-related settings (applies live) and refresh. */
  const save = async (patch: (c: Config) => Partial<Config>, label: string) => {
    setBusy(label);
    setMsg(null);
    try {
      const cfg = await api.config();
      await api.saveConfig({ ...cfg, ...patch(cfg) });
      await load();
      await refreshModels();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(null);
    }
  };

  const updateServer = (id: string, f: (s: ServerCfg) => ServerCfg | null) =>
    save(
      (c) => ({
        servers: c.servers.map((s) => (s.id === id ? f(s) : s)).filter((s): s is ServerCfg => s !== null),
      }),
      id,
    );

  const start = async (id: string) => {
    setBusy(id);
    setMsg(null);
    try {
      await api.startServer(id);
      await load();
      await refreshModels();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(null);
    }
  };

  const rescan = async () => {
    setBusy("rescan");
    try {
      await api.syncSources();
      await load();
      await refreshModels();
    } finally {
      setBusy(null);
    }
  };

  return (
    <section className="settings-section">
      <div className="row between">
        <h3>Model sources</h3>
        <button className="btn ghost sm" onClick={rescan} disabled={busy === "rescan"}>
          <RefreshCw size={13} className={busy === "rescan" ? "spin" : ""} /> Rescan
        </button>
      </div>
      <p className="muted small">
        Use models you already have in other apps — no copies, no re-downloads. Cranium runs GGUF files with llama.cpp and MLX folders with its MLX
        runtime, straight from the other app's storage. Anything it can't run itself goes to that app's own server, started on demand.
      </p>

      <h4 className="sub">Model folders</h4>
      {imports?.map((i) => (
        <div key={i.id} className="row gap source-row">
          <label className="switch">
            <input
              type="checkbox"
              checked={i.enabled}
              disabled={!!busy}
              onChange={(e) => save(() => ({ [`import_${i.id}`]: e.target.checked }) as Partial<Config>, i.id)}
            />
            <span />
          </label>
          <div className="grow">
            <div className="strong">{i.name}</div>
            <div className="muted small">
              {i.path ? (
                <>
                  {i.enabled ? `${i.found} model${i.found === 1 ? "" : "s"} run directly` : "off"}
                  {i.enabled && i.skipped > 0 && ` · ${i.skipped} other${i.skipped === 1 ? "" : "s"} (unsupported or not chat models) via ${i.name}'s server`}
                </>
              ) : (
                "not installed"
              )}
            </div>
          </div>
          {i.path && (
            <button className="icon-btn" title={i.path} onClick={() => reveal(i.path!)}>
              <FolderOpen size={15} />
            </button>
          )}
        </div>
      ))}

      <div className="row between">
        <h4 className="sub">Connected servers</h4>
        <label className="row gap small muted">
          Auto-detect
          <label className="switch">
            <input type="checkbox" checked={autodetect} disabled={!!busy} onChange={(e) => save(() => ({ autodetect_servers: e.target.checked }), "auto")} />
            <span />
          </label>
        </label>
      </div>
      {servers.map((s) => (
        <ServerRow key={s.id} s={s} busy={busy === s.id} onUpdate={(f) => updateServer(s.id, f)} onStart={() => start(s.id)} />
      ))}
      {servers.length === 0 && <div className="muted small">No servers. Install oMLX, LM Studio or Ollama, or add any OpenAI-compatible endpoint.</div>}

      {adding ? (
        <AddServer
          onCancel={() => setAdding(false)}
          onAdd={(srv) => {
            setAdding(false);
            save((c) => ({ servers: [...c.servers.filter((x) => x.id !== srv.id), srv] }), srv.id);
          }}
        />
      ) : (
        <button className="btn sm" style={{ alignSelf: "flex-start" }} onClick={() => setAdding(true)}>
          <Plus size={14} /> Add server
        </button>
      )}
      {msg && <div className="banner err">{msg}</div>}
    </section>
  );
}

function ServerRow({
  s,
  busy,
  onUpdate,
  onStart,
}: {
  s: ServerStatus;
  busy: boolean;
  onUpdate: (f: (s: ServerCfg) => ServerCfg | null) => void;
  onStart: () => void;
}) {
  const [key, setKey] = useState(s.api_key ?? "");
  const [url, setUrl] = useState(s.url);
  const dirty = key !== (s.api_key ?? "") || url !== s.url;
  const needsKey = s.error?.includes("API key");

  return (
    <div className={`server-row ${s.enabled ? "" : "disabled"}`}>
      <div className="row gap">
        <i className={`dot ${s.error ? "err" : s.online ? "on" : "off"}`} />
        <div className="grow">
          <div className="strong">
            {s.name} {s.detected && <span className="muted small">· detected</span>}
          </div>
          <div className="muted small">
            {!s.enabled
              ? "disabled"
              : s.error
                ? s.error
                : `${s.online ? "running" : s.can_start ? "stopped — starts on demand" : "not reachable"} · ${s.models} model${s.models === 1 ? "" : "s"}`}
          </div>
        </div>
        {s.enabled && !s.online && s.can_start && (
          <button className="btn sm" disabled={busy} onClick={onStart}>
            {busy ? <span className="spinner" /> : <Play size={13} />} Start
          </button>
        )}
        <label className="switch" title={s.enabled ? "Disable" : "Enable"}>
          <input type="checkbox" checked={s.enabled} disabled={busy} onChange={(e) => onUpdate((x) => ({ ...x, enabled: e.target.checked }))} />
          <span />
        </label>
      </div>
      {s.enabled && (
        <div className="row gap">
          <input className="mono small grow" value={url} onChange={(e) => setUrl(e.target.value)} />
          <input
            className={`grow ${needsKey ? "attention" : ""}`}
            type="password"
            placeholder={needsKey ? "API key required" : "API key (optional)"}
            value={key}
            onChange={(e) => setKey(e.target.value)}
          />
          {dirty && (
            <button className="btn primary sm" disabled={busy} onClick={() => onUpdate((x) => ({ ...x, url, api_key: key || null }))}>
              Save
            </button>
          )}
          {!s.detected && (
            <button className="icon-btn" title="Remove server" onClick={() => onUpdate(() => null)}>
              <Trash2 size={14} />
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function AddServer({ onAdd, onCancel }: { onAdd: (s: ServerCfg) => void; onCancel: () => void }) {
  const [name, setName] = useState("");
  const [url, setUrl] = useState("http://127.0.0.1:8080/v1");
  const [key, setKey] = useState("");
  const id = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "server";
  return (
    <div className="server-row">
      <div className="grid2">
        <label className="field">
          <span>Name</span>
          <input autoFocus placeholder="e.g. vLLM box" value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="field">
          <span>API key</span>
          <input type="password" placeholder="optional" value={key} onChange={(e) => setKey(e.target.value)} />
        </label>
      </div>
      <label className="field">
        <span>OpenAI-compatible URL</span>
        <input className="mono" value={url} onChange={(e) => setUrl(e.target.value)} />
        <small className="muted">
          Models appear as <code>@{id}/…</code>
        </small>
      </label>
      <div className="row gap end">
        <button className="btn ghost sm" onClick={onCancel}>
          Cancel
        </button>
        <button
          className="btn primary sm"
          disabled={!name.trim() || !url.trim()}
          onClick={() => onAdd({ id, name: name.trim(), url: url.trim(), api_key: key || null, enabled: true, kind: "openai", start_command: [] })}
        >
          Add
        </button>
      </div>
    </div>
  );
}
