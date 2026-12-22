import { useEffect, useState } from "react";
import MlxRuntime from "../components/MlxRuntime";
import LlamaRuntime from "../components/LlamaRuntime";
import { CheckCircle2, CircleGauge, Cpu, FolderOpen, Globe, Package } from "lucide-react";
import { Config, EngineInfo, api, fmtBytes, reveal, memoryLabel } from "../api";
import Sources from "../components/Sources";
import RemoteAccess from "../components/RemoteAccess";
import KvCache from "../components/KvCache";

const TABS = [
  { id: "engine", label: "Engine", icon: Cpu },
  { id: "performance", label: "Performance", icon: CircleGauge },
  { id: "models", label: "Models", icon: Package },
  { id: "remote", label: "Remote access", icon: Globe },
] as const;
type Tab = (typeof TABS)[number]["id"];

// Tabs whose fields are saved with the Save button. Sources and Remote access save themselves.
const SAVED_TABS: Tab[] = ["engine", "performance", "models"];
const TAB_KEY = "cranium.settings.tab";

function initialTab(): Tab {
  try {
    const t = localStorage.getItem(TAB_KEY);
    if (TABS.some((x) => x.id === t)) return t as Tab;
  } catch {}
  return "engine";
}

export default function Settings({ engine }: { engine: EngineInfo }) {
  const [cfg, setCfg] = useState<Config | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const [tab, setTabState] = useState<Tab>(initialTab);

  const setTab = (t: Tab) => {
    setTabState(t);
    try {
      localStorage.setItem(TAB_KEY, t);
    } catch {}
  };

  useEffect(() => {
    api.config().then(setCfg).catch((e) => setError(e.message));
  }, []);

  if (!cfg) return <div className="page">{error ? <div className="banner err">{error}</div> : <div className="muted pad">Loading…</div>}</div>;

  const up = (patch: Partial<Config>) => {
    setCfg({ ...cfg, ...patch });
    setSaved(null);
    setDirty(true);
  };

  const save = async () => {
    try {
      // Keep server/source edits made by the self-saving sections.
      const fresh = await api.config();
      const r = await api.saveConfig({ ...cfg, servers: fresh.servers, public: fresh.public, import_ollama: fresh.import_ollama, import_lmstudio: fresh.import_lmstudio, import_omlx: fresh.import_omlx, autodetect_servers: fresh.autodetect_servers });
      setSaved(r.restart_required ? "Saved. Restart Cranium to apply engine changes." : "Saved.");
      setError(null);
      setDirty(false);
    } catch (e: any) {
      setError(e.message);
    }
  };

  return (
    <div className="page narrow">
      <header className="page-head settings-head" data-tauri-drag-region>
        <h1>Settings</h1>
        <nav className="tabs settings-tabs" role="tablist">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}>
              <Icon size={14} /> {label}
            </button>
          ))}
        </nav>
      </header>

      <div className="settings-panel" role="tabpanel">
        {tab === "engine" && (
          <>
            <section className="settings-section">
              <h3>Runtimes</h3>
              <div className="status-line">
                <CheckCircle2 size={16} className="ok" />
                <span>
                  API at <code>{engine.url}</code> — {engine.embedded ? "running inside this app" : "attached to an external cranium daemon"}
                </span>
              </div>
              <LlamaRuntime />
              {cfg.mlx?.supported && <MlxRuntime info={cfg.mlx} onChange={() => api.config().then(setCfg)} />}
            </section>

            <section className="settings-section">
              <h3>Server</h3>
              <label className="field">
                <span>Listen address</span>
                <input className="mono" value={cfg.host} onChange={(e) => up({ host: e.target.value })} />
                <small className="muted">Use 127.0.0.1:11434 to replace Ollama for existing tools.</small>
              </label>
              <p className="muted small">
                Point any Ollama client at <code>{engine.url}</code>, or OpenAI clients at <code>{engine.url}/v1</code>.
              </p>
            </section>

            <section className="settings-section">
              <h3>Advanced</h3>
              <label className="field">
                <span>Custom llama-server path</span>
                <input className="mono" placeholder="Auto-detect from PATH" value={cfg.llama_server ?? ""} onChange={(e) => up({ llama_server: e.target.value || null })} />
                <small className="muted">Overrides the llama.cpp runtime above.</small>
              </label>
              <label className="field">
                <span>Extra llama-server flags (all models)</span>
                <input
                  className="mono"
                  placeholder="e.g. --cache-type-k q8_0 --cache-type-v q8_0"
                  value={cfg.extra_args.join(" ")}
                  onChange={(e) => up({ extra_args: e.target.value.trim() ? e.target.value.split(/\s+/) : [] })}
                />
              </label>
            </section>
          </>
        )}

        {tab === "performance" && (
          <>
            <section className="settings-section">
              <h3>Memory &amp; context</h3>
              {cfg.memory ? (
                <p className="muted small">
                  {cfg.memory.kind === "system"
                    ? `No GPU found: models run on the CPU, using up to ${fmtBytes(cfg.memory.budget)} of ${fmtBytes(cfg.memory.system)} system memory.`
                    : `${memoryLabel(cfg.memory)}: ${fmtBytes(cfg.memory.total)}${cfg.memory.kind === "unified" ? ` (the GPU's share of ${fmtBytes(cfg.memory.system)} unified memory)` : ""}. Models are fully offloaded, so this is what limits them: context sizes are planned to fit it and idle models are unloaded beyond ${fmtBytes(cfg.memory.budget)}.`}
                </p>
              ) : null}
              <div className="grid2">
                <label className="field">
                  <span>Context window</span>
                  <select value={cfg.default_ctx} onChange={(e) => up({ default_ctx: Number(e.target.value) })}>
                    <option value={0}>Automatic — fit to free memory</option>
                    {[4096, 8192, 16384, 32768, 65536, 131072].map((n) => (
                      <option key={n} value={n}>
                        {n.toLocaleString()} tokens
                      </option>
                    ))}
                  </select>
                  <small className="muted">
                    {cfg.default_ctx === 0
                      ? "Sized per model from its architecture and the memory left after its weights; switches to an 8-bit KV cache when space is tight."
                      : "Used for every model unless the model or request sets its own."}
                  </small>
                </label>
                {cfg.default_ctx === 0 && (
                  <label className="field">
                    <span>Automatic context limit</span>
                    <select value={cfg.max_auto_ctx} onChange={(e) => up({ max_auto_ctx: Number(e.target.value) })}>
                      {[32768, 65536, 131072, 262144, 1048576].map((n) => (
                        <option key={n} value={n}>
                          {n >= 1048576 ? "1M" : `${n / 1024}k`} tokens
                        </option>
                      ))}
                    </select>
                    <small className="muted">Bigger windows reserve more memory for every loaded model.</small>
                  </label>
                )}
                <label className="field">
                  <span>GPU layers</span>
                  <input type="number" value={cfg.gpu_layers} onChange={(e) => up({ gpu_layers: Number(e.target.value) })} />
                  <small className="muted">999 = automatic (llama.cpp fits layers to free GPU memory)</small>
                </label>
                <label className="field">
                  <span>Max loaded models</span>
                  <input type="number" min={1} value={cfg.max_loaded_models} onChange={(e) => up({ max_loaded_models: Number(e.target.value) })} />
                </label>
                <label className="field">
                  <span>Unload idle models after</span>
                  <select value={cfg.keep_alive_secs} onChange={(e) => up({ keep_alive_secs: Number(e.target.value) })}>
                    <option value={60}>1 minute</option>
                    <option value={300}>5 minutes</option>
                    <option value={900}>15 minutes</option>
                    <option value={3600}>1 hour</option>
                    <option value={-1}>Never</option>
                  </select>
                </label>
              </div>
            </section>

            <section className="settings-section">
              <h3>Generation</h3>
              <div className="grid2">
                <label className="field">
                  <span>Parallel requests per model</span>
                  <input type="number" min={1} value={cfg.parallel} onChange={(e) => up({ parallel: Number(e.target.value) })} />
                </label>
                <label className="field">
                  <span>Flash attention</span>
                  <select value={cfg.flash_attn} onChange={(e) => up({ flash_attn: e.target.value })}>
                    <option value="auto">Auto</option>
                    <option value="on">On</option>
                    <option value="off">Off</option>
                  </select>
                </label>
                <label className="field">
                  <span>Speculative decoding</span>
                  <select value={cfg.speculative ?? "auto"} onChange={(e) => up({ speculative: e.target.value })}>
                    <option value="auto">Auto — use the model's MTP heads when it has them</option>
                    <option value="mtp">MTP</option>
                    <option value="ngram">N-gram (helps only very repetitive output)</option>
                    <option value="off">Off</option>
                  </select>
                </label>
              </div>
            </section>

            <section className="settings-section">
              <h3>Prompt cache</h3>
              <div className="grid2">
                <label className="field">
                  <span>Prompt cache</span>
                  <select value={(cfg.cache_prompt ?? true) ? "on" : "off"} onChange={(e) => up({ cache_prompt: e.target.value === "on" })}>
                    <option value="on">On — only process what's new in a prompt</option>
                    <option value="off">Off — process every prompt from the start</option>
                  </select>
                </label>
                {(cfg.cache_prompt ?? true) && (
                  <label className="field">
                    <span>Prompt cache reuse</span>
                    <select value={cfg.cache_reuse ?? 256} onChange={(e) => up({ cache_reuse: Number(e.target.value) })}>
                      <option value={0}>Off — reuse the matching beginning only</option>
                      {[64, 128, 256, 512, 1024]
                        .concat([64, 128, 256, 512, 1024].includes(cfg.cache_reuse ?? 256) || !cfg.cache_reuse ? [] : [cfg.cache_reuse])
                        .sort((a, b) => a - b)
                        .map((n) => (
                          <option key={n} value={n}>
                            Chunks of {n}+ tokens
                          </option>
                        ))}
                    </select>
                    <small className="muted">Also reuses cached text that moved, such as after an early message is dropped or edited (llama.cpp models).</small>
                  </label>
                )}
              </div>
            </section>

            {cfg.mlx?.supported && <KvCache cfg={cfg} up={up} />}

            {cfg.mlx?.supported && (
              <section className="settings-section">
                <h3>Model code</h3>
                <div className="row between">
                  <span>Let MLX models run their own code</span>
                  <label className="switch">
                    <input type="checkbox" checked={cfg.trust_remote_code ?? true} onChange={(e) => up({ trust_remote_code: e.target.checked })} />
                    <span />
                  </label>
                </div>
                <p className="muted small">
                  Some models ship Python files, such as a custom tokenizer, that must run for them to load. These run on your Mac with your permissions, so
                  only use models from publishers you trust. When off, those models won't load.
                </p>
              </section>
            )}
          </>
        )}

        {tab === "models" && (
          <>
            <Sources />

            <section className="settings-section">
              <h3>Hugging Face</h3>
              <label className="field">
                <span>Access token</span>
                <input type="password" placeholder="hf_… (needed only for gated models)" value={cfg.hf_token ?? ""} onChange={(e) => up({ hf_token: e.target.value })} />
                <small className="muted">Also read from HF_TOKEN or `huggingface-cli login`.</small>
              </label>
            </section>

            <section className="settings-section">
              <h3>Storage</h3>
              <div className="row gap wrap">
                <button className="btn sm" onClick={() => cfg.models_dir && reveal(cfg.models_dir)}>
                  <FolderOpen size={14} /> Models folder
                </button>
                <button className="btn sm" onClick={() => cfg.home && reveal(cfg.home)}>
                  <FolderOpen size={14} /> Cranium folder
                </button>
              </div>
              <p className="muted small mono">{cfg.models_dir}</p>
            </section>
          </>
        )}

        {tab === "remote" && <RemoteAccess />}
      </div>

      {(SAVED_TABS.includes(tab) || dirty) && (
        <div className="save-bar">
          {error && <span className="err small">{error}</span>}
          {!error && dirty && <span className="muted small">Unsaved changes</span>}
          {!error && !dirty && saved && <span className="muted small">{saved}</span>}
          <button className="btn primary" onClick={save} disabled={!dirty}>
            Save settings
          </button>
        </div>
      )}
      <p className="muted small center">Cranium {engine.version}</p>
    </div>
  );
}
