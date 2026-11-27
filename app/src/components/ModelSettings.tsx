import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { Config, LoadSettings, Model, ModelParams, PlanPreview, ShowInfo, api, fmtBytes } from "../api";
import { refreshModels } from "../store";

const CACHE_TYPES = ["f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "f32"];
const CTX_PRESETS = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

/** Every setting a model can override. Empty = automatic / global default. */
export default function ModelSettings({
  model,
  info,
  mlx,
  loaded,
  onDirtyChange,
}: {
  model: Model;
  info: ShowInfo;
  mlx: boolean;
  loaded: boolean | null;
  onDirtyChange?: (dirty: boolean) => void;
}) {
  const saved = info.cranium.params;
  const [p, setP] = useState<ModelParams>(() => normalize(saved));
  const [cfg, setCfg] = useState<Config | null>(null);
  const [preview, setPreview] = useState<PlanPreview | null>(null);
  const [status, setStatus] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [variant, setVariant] = useState("");
  const dirty = JSON.stringify(normalize(saved)) !== JSON.stringify(p);
  const maxCtx = info.cranium.context_length ?? 0;
  useEffect(() => onDirtyChange?.(dirty), [dirty]);

  useEffect(() => {
    api.config().then(setCfg).catch(() => {});
  }, []);

  // Live preview of context & memory for the settings being edited.
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (mlx) return;
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      api.previewPlan(model.name, p.num_ctx ?? null, p.load).then(setPreview).catch(() => {});
    }, 250);
  }, [model.name, mlx, JSON.stringify(p.num_ctx), JSON.stringify(p.load)]);

  const setLoad = (patch: Partial<LoadSettings>) => setP({ ...p, load: clean({ ...p.load, ...patch }) });
  const setOpt = (k: string, v: number | undefined) => {
    const o = { ...p.options };
    if (v === undefined || Number.isNaN(v)) delete o[k];
    else o[k] = v;
    setP({ ...p, options: o });
  };

  const save = async () => {
    setBusy(true);
    setStatus(null);
    try {
      const r = await api.saveModelSettings(model.name, p);
      setStatus({ kind: "ok", text: r.loaded ? "Saved — the model reloads with these settings on its next request." : "Saved." });
      await refreshModels();
    } catch (e: any) {
      setStatus({ kind: "err", text: e.message });
    } finally {
      setBusy(false);
    }
  };

  const reloadNow = async () => {
    setBusy(true);
    try {
      await api.unload(model.name);
      await api.load(model.name);
      setStatus({ kind: "ok", text: "Reloaded with the saved settings." });
    } catch (e: any) {
      setStatus({ kind: "err", text: e.message });
    } finally {
      setBusy(false);
    }
  };

  const saveAsVariant = async () => {
    if (!variant.trim()) return;
    setBusy(true);
    try {
      await api.create({ model: variant.trim(), from: model.name });
      await api.saveModelSettings(variant.trim(), p);
      await refreshModels();
      setStatus({ kind: "ok", text: `Created “${variant.trim()}” with these settings (same weights, no extra disk).` });
      setVariant("");
    } catch (e: any) {
      setStatus({ kind: "err", text: e.message });
    } finally {
      setBusy(false);
    }
  };

  const plan = preview?.plan;
  const g = cfg;
  const o = p.options as Record<string, number | undefined>;

  return (
    <div className="msettings">
      {/* live summary */}
      {!mlx && plan && (
        <div className="plan-card">
          <div className="row between">
            <span className="strong">{plan.ctx.toLocaleString()} token context</span>
            <span className="muted small">
              ≈ {fmtBytes(plan.weights_bytes + plan.kv_bytes)} · {plan.cache_type} KV {fmtBytes(plan.kv_bytes)}
            </span>
          </div>
          <div className="muted small">{plan.reason}</div>
          {preview?.problem && (
            <div className="small err row gap4">
              <AlertTriangle size={12} /> {preview.problem}
            </div>
          )}
        </div>
      )}

      <Section title="Memory & context">
        {mlx ? (
          <Field label="Context window" hint="MLX grows its cache as needed — no fixed window to set">
            <input disabled value={maxCtx ? `up to ${maxCtx.toLocaleString()} tokens` : "dynamic"} />
          </Field>
        ) : (
        <Field label="Context window" hint={maxCtx ? `model maximum ${maxCtx.toLocaleString()}` : undefined}>
          <select value={p.num_ctx ?? 0} onChange={(e) => setP({ ...p, num_ctx: Number(e.target.value) || undefined })}>
            <option value={0}>{g && g.default_ctx > 0 ? `Global default (${g.default_ctx.toLocaleString()})` : "Automatic — fit to memory"}</option>
            {CTX_PRESETS.filter((n) => !maxCtx || n <= maxCtx).map((n) => (
              <option key={n} value={n}>
                {n.toLocaleString()} tokens
              </option>
            ))}
          </select>
        </Field>
        )}
        {!mlx && (
          <>
            <Field label="KV cache — keys" hint="lower precision = more context per GB">
              <Select value={p.load.cache_type_k} auto="Automatic" options={CACHE_TYPES} onChange={(v) => setLoad({ cache_type_k: v })} />
            </Field>
            <Field label="KV cache — values" hint="quantised values need flash attention">
              <Select value={p.load.cache_type_v} auto="Automatic" options={CACHE_TYPES} onChange={(v) => setLoad({ cache_type_v: v })} />
            </Field>
            <Field label="Flash attention">
              <Select value={p.load.flash_attn} auto={`Global (${g?.flash_attn ?? "auto"})`} options={["auto", "on", "off"]} onChange={(v) => setLoad({ flash_attn: v })} />
            </Field>
            <Field label="Speculative decoding" hint="MTP uses the model's own draft heads; n-gram reuses text from the context">
              <Select
                value={p.load.speculative}
                auto={`Global (${g?.speculative ?? "auto"})`}
                options={["auto", "mtp", "ngram", "off"]}
                onChange={(v) => setLoad({ speculative: v })}
              />
            </Field>
            <Field label="Draft tokens" hint="tokens guessed per step; higher helps when guesses are usually right">
              <NumInput value={p.load.spec_draft_max} placeholder="llama.cpp default" onChange={(v) => setLoad({ spec_draft_max: v })} />
            </Field>
            <Field label="GPU layers" hint="999 = all; lower to keep part of the model on the CPU">
              <NumInput value={p.load.gpu_layers} placeholder={g ? (g.gpu_layers === 999 ? "automatic" : String(g.gpu_layers)) : ""} onChange={(v) => setLoad({ gpu_layers: v })} />
            </Field>
            <Field label="MoE experts on CPU" hint="first N layers' experts stay in RAM (big MoE models)">
              <NumInput value={p.load.n_cpu_moe} placeholder="0" onChange={(v) => setLoad({ n_cpu_moe: v })} />
            </Field>
            <Field label="Load mode" hint="mlock keeps the weights from being swapped out">
              <Select value={p.load.load_mode} auto="Automatic (mmap)" options={["mmap", "mlock", "mmap+mlock", "none", "dio"]} onChange={(v) => setLoad({ load_mode: v })} />
            </Field>
          </>
        )}
        {mlx && (
          <Field label="KV cache bits" hint="quantise the cache to save memory">
            <Select
              value={p.load.mlx_kv_bits?.toString()}
              auto="Full precision"
              options={["8", "4"]}
              onChange={(v) => setLoad({ mlx_kv_bits: v ? Number(v) : undefined })}
            />
          </Field>
        )}
      </Section>

      <Section title="Performance">
        {!mlx ? (
          <>
            <Field label="Batch size" hint="tokens per prompt-processing step">
              <NumInput value={p.load.batch_size} placeholder="2048" onChange={(v) => setLoad({ batch_size: v })} />
            </Field>
            <Field label="Micro-batch size" hint="larger = faster prompts, more memory">
              <NumInput value={p.load.ubatch_size} placeholder="512" onChange={(v) => setLoad({ ubatch_size: v })} />
            </Field>
            <Field label="Threads (generation)">
              <NumInput value={p.load.threads} placeholder="automatic" onChange={(v) => setLoad({ threads: v })} />
            </Field>
            <Field label="Threads (prompt)">
              <NumInput value={p.load.threads_batch} placeholder="automatic" onChange={(v) => setLoad({ threads_batch: v })} />
            </Field>
            <Field label="Parallel requests" hint="slots sharing the context">
              <NumInput value={p.load.parallel} placeholder={g ? String(g.parallel) : ""} onChange={(v) => setLoad({ parallel: v })} />
            </Field>
          </>
        ) : (
          <>
            <Field label="Prefill step" hint="prompt tokens per step">
              <NumInput value={p.load.mlx_prefill_step} placeholder="2048" onChange={(v) => setLoad({ mlx_prefill_step: v })} />
            </Field>
            <Field label="Max response tokens (default)">
              <NumInput value={p.load.mlx_max_tokens} placeholder="32768" onChange={(v) => setLoad({ mlx_max_tokens: v })} />
            </Field>
          </>
        )}
        <Field label="Unload when idle after">
          <select
            value={p.load.keep_alive_secs ?? ""}
            onChange={(e) => setLoad({ keep_alive_secs: e.target.value === "" ? undefined : Number(e.target.value) })}
          >
            <option value="">Global ({g ? keepAliveLabel(g.keep_alive_secs) : "…"})</option>
            {[60, 300, 900, 3600, -1].map((v) => (
              <option key={v} value={v}>
                {keepAliveLabel(v)}
              </option>
            ))}
          </select>
        </Field>
      </Section>

      <Section title="Sampling defaults" note="Requests can still override these.">
        <Field label="Temperature">
          <NumInput step="0.05" value={o.temperature} placeholder="model default" onChange={(v) => setOpt("temperature", v)} />
        </Field>
        <Field label="Top P">
          <NumInput step="0.01" value={o.top_p} placeholder="model default" onChange={(v) => setOpt("top_p", v)} />
        </Field>
        <Field label="Top K">
          <NumInput value={o.top_k} placeholder="model default" onChange={(v) => setOpt("top_k", v)} />
        </Field>
        <Field label="Min P">
          <NumInput step="0.01" value={o.min_p} placeholder="model default" onChange={(v) => setOpt("min_p", v)} />
        </Field>
        <Field label="Repeat penalty">
          <NumInput step="0.01" value={o.repeat_penalty} placeholder="1.0" onChange={(v) => setOpt("repeat_penalty", v)} />
        </Field>
        <Field label="Presence penalty">
          <NumInput step="0.1" value={o.presence_penalty} placeholder="0" onChange={(v) => setOpt("presence_penalty", v)} />
        </Field>
        <Field label="Max response tokens">
          <NumInput value={o.num_predict} placeholder="unlimited" onChange={(v) => setOpt("num_predict", v)} />
        </Field>
        <Field label="Seed">
          <NumInput value={o.seed} placeholder="random" onChange={(v) => setOpt("seed", v)} />
        </Field>
      </Section>

      <Section title="Behaviour">
        <label className="field span2">
          <span>System prompt</span>
          <textarea rows={4} placeholder="Used when a conversation doesn't set its own." value={p.system ?? ""} onChange={(e) => setP({ ...p, system: e.target.value || undefined })} />
        </label>
      </Section>

      {!mlx && (
        <Section title="Advanced">
          <Field label="RoPE scaling" hint="for running beyond the trained context">
            <Select value={p.load.rope_scaling} auto="Model default" options={["none", "linear", "yarn"]} onChange={(v) => setLoad({ rope_scaling: v })} />
          </Field>
          <Field label="RoPE frequency scale">
            <NumInput step="0.01" value={p.load.rope_freq_scale} placeholder="model default" onChange={(v) => setLoad({ rope_freq_scale: v })} />
          </Field>
          <Field label="RoPE frequency base">
            <NumInput value={p.load.rope_freq_base} placeholder="model default" onChange={(v) => setLoad({ rope_freq_base: v })} />
          </Field>
          <Field label="YaRN original context">
            <NumInput value={p.load.yarn_orig_ctx} placeholder="model default" onChange={(v) => setLoad({ yarn_orig_ctx: v })} />
          </Field>
          <label className="row gap small span2">
            <input type="checkbox" checked={!!p.load.swa_full} onChange={(e) => setLoad({ swa_full: e.target.checked || undefined })} />
            Full-size cache for sliding-window layers (more memory, better long-context cache reuse)
          </label>
          <label className="field span2">
            <span>Extra llama-server flags</span>
            <input
              className="mono"
              placeholder="e.g. --override-kv tokenizer.ggml.add_bos_token=bool:false"
              value={(p.extra_args ?? []).join(" ")}
              onChange={(e) => setP({ ...p, extra_args: e.target.value.trim() ? e.target.value.split(/\s+/) : [] })}
            />
          </label>
        </Section>
      )}

      <div className="msettings-bar">
        {status && <span className={`small ${status.kind === "err" ? "err" : "muted"}`}>{status.text}</span>}
        <div className="grow" />
        {dirty && (
          <button className="btn ghost sm" onClick={() => setP(normalize(saved))}>
            Discard
          </button>
        )}
        <button className="btn ghost sm" title="Clear every setting back to automatic" onClick={() => setP({ options: {}, load: {}, extra_args: [] })}>
          <RotateCcw size={13} /> Defaults
        </button>
        {loaded && !dirty && status?.kind === "ok" && (
          <button className="btn sm" disabled={busy} onClick={reloadNow}>
            Reload now
          </button>
        )}
        <button className="btn primary sm" disabled={!dirty || busy || !!preview?.problem} onClick={save}>
          Save
        </button>
      </div>
      <div className="row gap">
        <input className="grow" placeholder="Or save as a new variant, e.g. coder-32k" value={variant} onChange={(e) => setVariant(e.target.value)} />
        <button className="btn sm" disabled={!variant.trim() || busy} onClick={saveAsVariant}>
          Save as variant
        </button>
      </div>
    </div>
  );
}

function normalize(p: ModelParams): ModelParams {
  return { num_ctx: p.num_ctx || undefined, system: p.system || undefined, options: p.options ?? {}, extra_args: p.extra_args ?? [], load: clean(p.load ?? {}) };
}

/** Drop unset keys so "dirty" comparisons are stable. */
function clean<T extends object>(o: T): T {
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "" && !Number.isNaN(v))) as T;
}

function keepAliveLabel(s: number) {
  if (s < 0) return "never";
  if (s < 60) return `${s} seconds`;
  if (s < 3600) return `${s / 60} minute${s === 60 ? "" : "s"}`;
  return `${s / 3600} hour${s === 3600 ? "" : "s"}`;
}

function Section({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <div className="ms-section">
      <h4 className="sub">{title}</h4>
      {note && <div className="muted small">{note}</div>}
      <div className="grid2">{children}</div>
    </div>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <small className="muted">{hint}</small>}
    </label>
  );
}

function Select({ value, auto, options, onChange }: { value?: string; auto: string; options: string[]; onChange: (v: string | undefined) => void }) {
  return (
    <select value={value ?? ""} onChange={(e) => onChange(e.target.value || undefined)}>
      <option value="">{auto}</option>
      {options.map((o) => (
        <option key={o} value={o}>
          {o}
        </option>
      ))}
    </select>
  );
}

function NumInput({ value, placeholder, step, onChange }: { value?: number; placeholder?: string; step?: string; onChange: (v: number | undefined) => void }) {
  const [text, setText] = useState(value?.toString() ?? "");
  const last = useMemo(() => value, [value]);
  useEffect(() => {
    if (Number(text) !== last) setText(last?.toString() ?? "");
  }, [last]);
  return (
    <input
      type="number"
      step={step}
      placeholder={placeholder}
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        onChange(e.target.value.trim() === "" ? undefined : Number(e.target.value));
      }}
    />
  );
}
