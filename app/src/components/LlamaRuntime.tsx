import { useEffect, useState } from "react";
import { ArrowUpCircle, CheckCircle2, Download, RefreshCw, Trash2, XCircle } from "lucide-react";
import { LlamaStatus, api, fmtBytes } from "../api";

const REPO_LABEL: Record<string, string> = {
  official: "Official (ggml-org)",
  unsloth: "Unsloth (upstream + Unsloth patches)",
};
/** Build types each source publishes. */
const REPO_BACKENDS: Record<string, string[]> = {
  unsloth: ["metal", "cuda-12", "cuda-13", "vulkan", "cpu"],
};

const BACKEND_LABEL: Record<string, string> = {
  metal: "Metal (Apple GPU)",
  "cuda-12": "CUDA 12 (NVIDIA)",
  "cuda-13": "CUDA 13 (NVIDIA, newest drivers)",
  vulkan: "Vulkan (AMD / Intel / NVIDIA)",
  cpu: "CPU only",
  rocm: "ROCm (AMD)",
  sycl: "SYCL (Intel)",
};

/** Settings → Engine: Cranium's own llama.cpp — status, updates, versions. */
export default function LlamaRuntime() {
  const [st, setSt] = useState<LlamaStatus | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ text: string; pct?: number } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.llamaStatus().then(setSt).catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, []);
  if (!st) return null;

  const install = async (build?: string) => {
    setBusy("install");
    setError(null);
    setProgress({ text: "Starting…" });
    try {
      for await (const ev of await api.llamaInstall(build)) {
        if (ev.total && ev.completed !== undefined) setProgress({ text: ev.status, pct: (ev.completed / ev.total) * 100 });
        else if (ev.status) setProgress({ text: ev.status });
      }
      setProgress(null);
      await load();
    } catch (e: any) {
      setError(e.message);
      setProgress(null);
    } finally {
      setBusy(null);
    }
  };

  const act = async (label: string, f: () => Promise<unknown>) => {
    setBusy(label);
    setError(null);
    try {
      await f();
      await load();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  };

  const saveSetting = (patch: Record<string, unknown>) =>
    act("settings", async () => {
      const cfg = await api.config();
      await api.saveConfig({ ...cfg, ...patch } as any);
      await api.llamaCheck();
    });

  const a = st.active;
  const u = st.update;
  const releaseLabel = (b?: string, r?: string | null) => (r ? `${b} (${r})` : b);
  const ok = a.source !== "none";

  return (
    <div className="llama-card">
      <div className="row gap">
        {ok ? <CheckCircle2 size={16} className="ok" /> : <XCircle size={16} className="bad" />}
        <div className="grow">
          <div className="strong">
            {a.source === "managed"
              ? `Cranium's llama.cpp · ${st.current?.repo === "unsloth" ? `Unsloth ${st.current?.build}` : `build ${st.current?.build.slice(1)}`} · ${BACKEND_LABEL[st.current?.backend ?? ""] ?? st.current?.backend}`
              : a.source === "system"
                ? "System llama.cpp"
                : a.source === "custom"
                  ? "Custom llama-server"
                  : "llama.cpp isn't installed"}
          </div>
          <div className="muted small mono">{a.path ?? "Install Cranium's own copy below"}</div>
          {a.version && <div className="muted small">{a.version}</div>}
        </div>
        <button className="btn ghost sm" disabled={!!busy} onClick={() => act("check", () => api.llamaCheck())} title="Check for updates">
          <RefreshCw size={13} className={busy === "check" ? "spin" : ""} />
        </button>
      </div>

      {/* update / install banner */}
      {u?.error ? (
        <div className="small err">Update check failed: {u.error}</div>
      ) : !st.current ? (
        <div className="row gap update-row">
          <span className="grow small">
            Install Cranium's own llama.cpp{u?.build ? ` — ${releaseLabel(u.build, u.release)}` : ""}
            {u?.size ? ` · ${fmtBytes(u.size)}` : ""}. Updates are verified and you can roll back any time.
          </span>
          <button className="btn primary sm" disabled={!!busy} onClick={() => install()}>
            <Download size={13} /> Install
          </button>
        </div>
      ) : u?.available ? (
        <div className="row gap update-row">
          <ArrowUpCircle size={15} className="accent-text" />
          <span className="grow small">
            Update available: <b>{u.repo === "unsloth" ? "Unsloth " : ""}{releaseLabel(u.build, u.release)}</b>
            {u.repo === "unsloth" ? "" : ` on the ${u.channel} channel`}
            {u.size ? ` · ${fmtBytes(u.size)}` : ""}
          </span>
          <button className="btn primary sm" disabled={!!busy} onClick={() => install()}>
            Update
          </button>
        </div>
      ) : u?.build ? (
        <div className="muted small">
          Up to date — newest {u.repo === "unsloth" ? "Unsloth build" : `on the ${u.channel} channel`} is {releaseLabel(u.build, u.release)}
          {u.checked_at && ` · checked ${new Date(u.checked_at).toLocaleTimeString()}`}
        </div>
      ) : null}

      {progress && (
        <div className="stack" style={{ gap: 4 }}>
          <div className="small muted">{progress.text}</div>
          {progress.pct !== undefined && (
            <div className="progress">
              <div style={{ width: `${progress.pct}%` }} />
            </div>
          )}
        </div>
      )}

      <div className="grid2">
        <label className="field">
          <span>Use</span>
          <select value={st.settings.source} disabled={!!busy} onChange={(e) => saveSetting({ llama_source: e.target.value })}>
            <option value="auto">Automatic — Cranium's own if installed</option>
            <option value="managed">Cranium's own only</option>
            <option value="system">System llama.cpp{st.system ? ` (${st.system.path})` : " (not found)"}</option>
          </select>
        </label>
        <label className="field">
          <span>Source</span>
          <select value={st.settings.repo ?? "official"} disabled={!!busy} onChange={(e) => saveSetting({ llama_repo: e.target.value })}>
            {(st.repos ?? [{ id: "official" }]).map((r) => (
              <option key={r.id} value={r.id}>
                {REPO_LABEL[r.id] ?? r.id}
              </option>
            ))}
          </select>
          <small className="muted">
            {st.settings.repo === "unsloth"
              ? "Upstream builds plus Unsloth's patches: newer model support and NVIDIA speedups."
              : "The official builds from the llama.cpp project."}
          </small>
        </label>
        <label className="field">
          <span>Update channel</span>
          <select value={st.settings.channel} disabled={!!busy || st.settings.repo === "unsloth"} onChange={(e) => saveSetting({ llama_channel: e.target.value })}>
            <option value="stable">Stable — llama.cpp releases</option>
            <option value="latest">Latest — newest build (several a day)</option>
          </select>
        </label>
        <label className="field">
          <span>Build</span>
          <select value={st.settings.backend} disabled={!!busy} onChange={(e) => saveSetting({ llama_backend: e.target.value })}>
            <option value="auto">Automatic ({BACKEND_LABEL[st.auto_backend] ?? st.auto_backend})</option>
            {st.backends.filter((b) => !REPO_BACKENDS[st.settings.repo] || REPO_BACKENDS[st.settings.repo].includes(b)).map((b) => (
              <option key={b} value={b}>
                {BACKEND_LABEL[b] ?? b}
              </option>
            ))}
          </select>
        </label>
        <label className="row gap small" style={{ alignSelf: "end", paddingBottom: 8 }}>
          <input type="checkbox" checked={st.settings.auto_update} disabled={!!busy} onChange={(e) => saveSetting({ llama_auto_update: e.target.checked })} />
          Install updates automatically
        </label>
      </div>

      {st.installed.length > 0 && (
        <div className="stack" style={{ gap: 4 }}>
          <h4 className="sub">Installed versions</h4>
          {st.installed.map((i) => {
            const active = st.current?.id === i.id;
            return (
              <div key={i.id} className="row gap key-row">
                <span className="strong small mono">{i.build}</span>
                {i.repo === "unsloth" && <span className="cap">Unsloth</span>}
                <span className="muted small">{BACKEND_LABEL[i.backend] ?? i.backend}</span>
                <span className="muted small grow">installed {new Date(i.installed_at).toLocaleDateString()}</span>
                {active ? (
                  <span className="cap accent">active</span>
                ) : (
                  <>
                    <button className="btn sm" disabled={!!busy} onClick={() => act("use", () => api.llamaActivate(i.id))}>
                      Use
                    </button>
                    <button className="icon-btn" title="Remove" disabled={!!busy} onClick={() => act("rm", () => api.llamaRemove(i.id))}>
                      <Trash2 size={13} />
                    </button>
                  </>
                )}
              </div>
            );
          })}
          <div className="muted small">The previous version is kept so you can roll back. Loaded models restart on the chosen version when idle.</div>
        </div>
      )}
      {error && <div className="banner err">{error}</div>}
    </div>
  );
}
