import RequestDialog from "../components/RequestDialog";
import ModelSettingsDialog from "../components/ModelSettingsDialog";
import ConfirmButton from "../components/ConfirmButton";
import { useEffect, useRef, useState } from "react";
import { Power, RotateCw, ScrollText, SlidersHorizontal, X } from "lucide-react";
import { MemoryInfo, Running as R, StatsSnapshot, api, fmtBytes, fmtDuration, memoryLabel, shortName } from "../api";
import { useStore } from "../store";

type Activity = StatsSnapshot["inflight"][number];

export default function Running() {
  const [list, setList] = useState<R[] | null>(null);
  const [logsFor, setLogsFor] = useState<string | null>(null);
  const [mem, setMem] = useState<MemoryInfo | null>(null);
  const [activity, setActivity] = useState<Activity[]>([]);
  const [openReq, setOpenReq] = useState<number | null>(null);
  const [settingsFor, setSettingsFor] = useState<string | null>(null);
  const [reloading, setReloading] = useState<Set<string>>(new Set());
  const [errors, setErrors] = useState<Record<string, string>>({});
  const models = useStore((s) => s.models);

  /** Unload and load again with the model's current settings. */
  const reload = async (m: R) => {
    setReloading((s) => new Set(s).add(m.name));
    setErrors(({ [m.name]: _, ...rest }) => rest);
    try {
      await api.unload(m.name);
      await api.load(m.name);
    } catch (e: any) {
      setErrors((x) => ({ ...x, [m.name]: e.message }));
    } finally {
      setReloading((s) => {
        const n = new Set(s);
        n.delete(m.name);
        return n;
      });
    }
  };

  useEffect(() => {
    let alive = true;
    let n = 0;
    const tick = () => {
      if (n++ % 3 === 0) api.memory().then((m) => alive && setMem(m)).catch(() => {});
      api.ps().then((r) => alive && setList(r)).catch(() => {});
      api.stats().then((s) => alive && setActivity(s.inflight)).catch(() => {});
    };
    tick();
    const t = setInterval(tick, 1000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const used = (list ?? []).reduce((a, m) => a + m.size, 0);
  // mem.free counts idle models as reclaimable (they unload to make room).
  const idle = (list ?? []).some((m) => m.state !== "loading" && !m.server_name && m.active_requests === 0);

  return (
    <div className="split">
      <div className="page">
        <header className="page-head" data-tauri-drag-region>
          <h1>Running</h1>
          <p className="muted">Models currently loaded in memory. Idle models unload automatically.</p>
        </header>
        {mem && mem.total > 0 && (
          <div className="mem">
            <div className="row between small">
              <span>{memoryLabel(mem)}</span>
              <span className="muted">
                {fmtBytes(used)} of {fmtBytes(mem.total)} used by models · {fmtBytes(mem.free)} {idle ? "available for the next one (idle models unload to make room)" : "free for the next one"}
              </span>
            </div>
            <div className="progress">
              <div style={{ width: `${Math.min(100, (used / mem.total) * 100)}%` }} />
              {mem.budget < mem.total && (
                <i
                  className="budget"
                  title={`Idle models are unloaded beyond ${fmtBytes(mem.budget)}`}
                  style={{ left: `${(mem.budget / mem.total) * 100}%` }}
                />
              )}
            </div>
            {mem.devices.length > 1 && (
              <div className="muted small">
                {mem.devices.map((d) => `${d.id}: ${fmtBytes(d.free)} free of ${fmtBytes(d.total)}`).join(" · ")}
              </div>
            )}
            {mem.kind === "system" && (
              <div className="muted small">llama.cpp reports no GPU, so models run on the CPU and use system memory.</div>
            )}
          </div>
        )}
        {list && list.length === 0 && <div className="muted pad">Nothing loaded. Models load on first use.</div>}
        <div className="run-list">
          {list?.map((m) => (
            m.state === "loading" ? (
              <div key={m.name + "loading"} className="run-card">
                <div className="strong row gap">
                  <span className="spinner" /> {shortName(m.name)}
                </div>
                <div className="muted small">
                  Loading into memory… {fmtDuration(m.uptime_secs)}
                  {m.size ? ` · ${fmtBytes(m.size)}` : ""}
                </div>
                <div className="progress indeterminate">
                  <div />
                </div>
              </div>
            ) : (
            <div key={m.name + m.embedding} className="run-card">
              <div className="row between">
                <div>
                  <div className="strong">
                    {m.active_requests > 0 && <i className="live-dot" />}
                    {shortName(m.name)} {m.embedding && <span className="cap">embedding</span>}
                  </div>
                  <div className="muted small mono">{m.name}</div>
                </div>
                <div className="row gap">
                  {m.engine !== "server" && (
                    <button className="btn sm" onClick={() => setLogsFor(m.name)}>
                      <ScrollText size={14} /> Logs
                    </button>
                  )}
                  {m.engine !== "server" && models.some((x) => x.name === m.name) && (
                    <button className="btn sm" onClick={() => setSettingsFor(m.name)} title="Change load settings (saving can reload the model)">
                      <SlidersHorizontal size={14} /> Settings
                    </button>
                  )}
                  <ConfirmButton
                    className="btn sm"
                    disabled={reloading.has(m.name)}
                    title="Unload and load again"
                    icon={
                      <>
                        {reloading.has(m.name) ? <span className="spinner" /> : <RotateCw size={14} />} Reload
                      </>
                    }
                    skip={m.active_requests === 0}
                    question={`Answering ${m.active_requests} request${m.active_requests === 1 ? "" : "s"}; reloading cancels ${m.active_requests === 1 ? "it" : "them"}.`}
                    action="Reload anyway"
                    onConfirm={() => reload(m)}
                  />
                  <button className="btn sm" onClick={() => api.unload(m.name).catch(() => {})}>
                    <Power size={14} /> Unload
                  </button>
                </div>
              </div>
              {errors[m.name] && <div className="banner err">Reload failed: {errors[m.name]}</div>}
              {m.ctx_reason && <div className="muted small">Context: {m.ctx_reason}</div>}
              {m.vram_full && (
                <div className="banner warn">
                  GPU memory ran short: other programs needed VRAM after this model loaded, so Windows moved part of it into system RAM and it runs very
                  slowly. Cranium reloads it with a context that fits as soon as it's idle, or restarts it if it stops making progress for a minute. Closing
                  other GPU-heavy apps also helps.
                </div>
              )}
              {activity
                .filter((a) => a.model === m.name)
                .map((a) => (
                  <ActivityRow key={a.id} a={a} onOpen={setOpenReq} />
                ))}
              {m.engine === "server" ? (
              <div className="run-stats">
                <Stat k="Runs in" v={m.server_name ?? "Server"} />
                {m.size > 0 && <Stat k="Memory" v={fmtBytes(m.size)} />}
              </div>
              ) : (
              <div className="run-stats">
                <Stat k="Engine" v={m.engine === "mlx" ? "MLX" : m.engine === "mlx-vlm" ? "MLX (mlx-vlm)" : "llama.cpp"} />
                <Stat k="Memory" v={m.kv_bytes ? `${fmtBytes(m.size)} (${fmtBytes(m.kv_bytes)} KV)` : fmtBytes(m.size)} />
                <Stat
                  k="Context"
                  v={
                    m.engine?.startsWith("mlx")
                      ? `${m.context_length.toLocaleString()} max`
                      : `${m.context_length.toLocaleString()}${m.ctx_auto ? " · auto" : ""}${m.cache_type && m.cache_type !== "f16" ? ` · ${m.cache_type} KV` : ""}${m.speculative ? ` · ${m.speculative} speculative` : ""}`
                  }
                />
                <Stat k="Slots" v={`${m.parallel} parallel`} />
                <Stat k="Status" v={m.active_requests > 0 ? `${m.active_requests} active` : "idle"} />
                <Stat k="Uptime" v={fmtDuration(m.uptime_secs)} />
                <Stat k="Unloads in" v={m.expires_in_secs === null ? "never" : m.active_requests > 0 ? "—" : fmtDuration(m.expires_in_secs)} />
                <Stat k="PID / port" v={`${m.pid ?? "?"} / ${m.port}`} />
              </div>
              )}
            </div>
            )
          ))}
        </div>
      </div>
      {logsFor && <Logs model={logsFor} onClose={() => setLogsFor(null)} />}
      {openReq !== null && <RequestDialog id={openReq} onClose={() => setOpenReq(null)} />}
      {settingsFor && models.find((x) => x.name === settingsFor) && (
        <ModelSettingsDialog model={models.find((x) => x.name === settingsFor)!} onClose={() => setSettingsFor(null)} />
      )}
    </div>
  );
}

/** One request in flight on a model: phase, prompt progress, speed. */
export function ActivityRow({ a, onOpen }: { a: Activity; onOpen?: (id: number) => void }) {
  const label =
    a.phase === "loading"
      ? "Waiting for the model to load"
      : a.phase === "queued"
        ? "Queued — waiting for a free slot"
        : a.phase === "processing"
          ? a.progress_pct != null && (a.prompt_tokens ?? 0) >= 1024
            ? `Processing prompt ${Math.floor(a.progress_pct)}%`
            : "Reading prompt"
          : `Generating · ${a.gen_tokens} tokens${a.tok_per_sec ? ` · ${a.tok_per_sec.toFixed(1)} tok/s` : ""}`;
  return (
    <div className={`activity ${onOpen ? "clickable" : ""}`} onClick={() => onOpen?.(a.id)} title={onOpen ? "Show the prompt and reply" : undefined}>
      <div className="row gap small">
        <i className={`live-dot ${a.phase === "generating" ? "" : "idle"}`} />
        <span className="strong">{label}</span>
        <span className="muted grow">
          {a.client ? `${a.client} · ` : ""}
          {a.endpoint} · {fmtDuration(a.elapsed_ms / 1000)}
        </span>
        {a.phase === "processing" && a.prompt_tokens ? <span className="faint num">{a.prompt_tokens.toLocaleString()} prompt tokens</span> : null}
      </div>
      {a.phase === "processing" && a.progress_pct != null && (a.prompt_tokens ?? 0) >= 1024 && (
        <div className="progress">
          <div style={{ width: `${a.progress_pct}%` }} />
        </div>
      )}
    </div>
  );
}

function Stat({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="muted small">{k}</div>
      <div>{v}</div>
    </div>
  );
}

function Logs({ model, onClose }: { model: string; onClose: () => void }) {
  const [lines, setLines] = useState<string[]>([]);
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => {
    let alive = true;
    const tick = () => api.logs(model, 400).then((l) => alive && setLines(l)).catch(() => {});
    tick();
    const t = setInterval(tick, 2000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [model]);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [lines]);
  return (
    <aside className="side-panel wide">
      <div className="side-head">
        <h3>Logs — {shortName(model)}</h3>
        <button className="icon-btn" onClick={onClose}>
          <X size={16} />
        </button>
      </div>
      <pre className="codeblock logs" ref={ref}>
        {lines.join("\n")}
      </pre>
    </aside>
  );
}
