import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CopyPlus,
  Gauge,
  MemoryStick,
  MessageSquareText,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Timer,
  Wrench,
  X,
} from "lucide-react";
import { Config, LoadSettings, Model, ModelParams, PlanPreview, ShowInfo, api, fmtBytes } from "../api";
import { refreshModels } from "../store";

/* ------------------------------------------------------------------ */
/* Model facts the controls adapt to                                   */
/* ------------------------------------------------------------------ */

const CACHE_TYPES = ["f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "f32"];
const BATCHES = [128, 256, 512, 1024, 2048, 4096, 8192];

/** What llama.cpp uses when neither the model nor the user says otherwise. */
const LLAMA_DEFAULTS: Record<string, number> = { temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.0, presence_penalty: 0 };

const PRESETS: { id: string; label: string; hint: string; values: Record<string, number> }[] = [
  { id: "precise", label: "Precise", hint: "Focused, repeatable answers. Good for code and facts.", values: { temperature: 0.2, top_p: 0.9, top_k: 20, min_p: 0.05 } },
  { id: "balanced", label: "Balanced", hint: "A good everyday mix.", values: { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05 } },
  { id: "creative", label: "Creative", hint: "More varied, surprising writing.", values: { temperature: 1.0, top_p: 0.95, top_k: 100, min_p: 0.02 } },
];
const SAMPLING_KEYS = ["temperature", "top_p", "top_k", "min_p"];

function facts(info: ShowInfo) {
  const mi = info.model_info ?? {};
  const find = (suffix: string) => {
    const k = Object.keys(mi).find((k) => k.endsWith(suffix));
    const v = k ? Number(mi[k]) : NaN;
    return Number.isFinite(v) ? v : 0;
  };
  return {
    layers: find(".block_count"),
    experts: find(".expert_count"),
    mtp: find(".nextn_predict_layers") > 0,
  };
}

/* ------------------------------------------------------------------ */
/* Sections                                                            */
/* ------------------------------------------------------------------ */

type SectionId = "memory" | "speed" | "sampling" | "system" | "lifecycle" | "advanced";
const SECTIONS: { id: SectionId; label: string; icon: React.ComponentType<{ size?: number }> }[] = [
  { id: "memory", label: "Memory & context", icon: MemoryStick },
  { id: "speed", label: "Speed", icon: Gauge },
  { id: "sampling", label: "Sampling", icon: SlidersHorizontal },
  { id: "system", label: "System prompt", icon: MessageSquareText },
  { id: "lifecycle", label: "Idle unload", icon: Timer },
  { id: "advanced", label: "Advanced", icon: Wrench },
];

/** Which saved keys belong to which section (for the "customised" counts). */
const SECTION_KEYS: Record<SectionId, string[]> = {
  memory: ["num_ctx", "load.cache_type_k", "load.cache_type_v", "load.flash_attn", "load.gpu_layers", "load.n_cpu_moe", "load.mlx_kv_bits"],
  speed: ["load.speculative", "load.spec_draft_max", "load.parallel", "load.batch_size", "load.ubatch_size", "load.cache_prompt", "load.cache_reuse", "load.mlx_prefill_step", "load.mlx_max_tokens"],
  sampling: ["thinking", "options.*"],
  system: ["system"],
  lifecycle: ["load.keep_alive_secs"],
  advanced: ["load.load_mode", "load.threads", "load.threads_batch", "load.rope_scaling", "load.rope_freq_base", "load.rope_freq_scale", "load.yarn_orig_ctx", "load.swa_full", "extra_args"],
};

function customisedIn(p: ModelParams, dv: ModelParams, id: SectionId): number {
  let n = 0;
  for (const key of SECTION_KEYS[id]) {
    if (key === "options.*") {
      for (const k of new Set([...Object.keys(p.options), ...Object.keys(dv.options)])) if (!same(p.options[k], dv.options[k])) n++;
    } else if (!same(get(p, key), get(dv, key))) n++;
  }
  return n;
}

const ROPE = ["load.rope_scaling", "load.rope_freq_base", "load.rope_freq_scale", "load.yarn_orig_ctx"];

const Query = createContext("");

/* ------------------------------------------------------------------ */
/* The settings panel                                                  */
/* ------------------------------------------------------------------ */

/** Every setting a model can override. Unset = automatic / global default. */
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
  const [saved, setSaved] = useState(() => normalize(info.cranium.params));
  const [p, setP] = useState<ModelParams>(saved);
  const [cfg, setCfg] = useState<Config | null>(null);
  const [preview, setPreview] = useState<PlanPreview | null>(() =>
    info.cranium.plan ? { plan: info.cranium.plan, memory_budget: info.cranium.memory_budget ?? 0, problem: null } : null,
  );
  const [status, setStatus] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState<SectionId>("memory");
  const [variantOpen, setVariantOpen] = useState(false);
  const [variant, setVariant] = useState("");
  const scroller = useRef<HTMLDivElement>(null);

  const f = useMemo(() => facts(info), [info]);
  // What the model came with; "changed" and "Default" are relative to this.
  const dv = useMemo(() => normalize(info.cranium.defaults ?? { options: {}, load: {} }), [info]);
  const ch = (...paths: string[]) => paths.some((k) => !same(get(p, k), get(dv, k)));
  const rs = (...paths: string[]) => setP((cur) => paths.reduce((acc, k) => put(acc, k, get(dv, k)), cur));
  const changes = countChanges(saved, p);
  const dirty = changes > 0;
  const maxCtx = info.cranium.context_length ?? 0;
  useEffect(() => {
    onDirtyChange?.(dirty);
  }, [dirty]);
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
    }, 200);
  }, [model.name, mlx, JSON.stringify(p.num_ctx), JSON.stringify(p.load)]);

  // Scroll-spy: highlight the section being read.
  const sectionTop = (el: HTMLElement) => el.getBoundingClientRect().top - scroller.current!.getBoundingClientRect().top + scroller.current!.scrollTop;
  const jumping = useRef(0);
  const onScroll = () => {
    const el = scroller.current;
    if (!el || Date.now() < jumping.current) return;
    const secs = Array.from(el.querySelectorAll<HTMLElement>("[data-section]"));
    let cur = secs[0]?.dataset.section as SectionId | undefined;
    for (const s of secs) if (sectionTop(s) <= el.scrollTop + 80) cur = s.dataset.section as SectionId;
    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 4) cur = secs[secs.length - 1]?.dataset.section as SectionId;
    if (cur) setActive(cur);
  };
  const jump = (id: SectionId) => {
    const el = scroller.current?.querySelector<HTMLElement>(`[data-section="${id}"]`);
    if (!el || !scroller.current) return;
    jumping.current = Date.now() + 600;
    scroller.current.scrollTo({ top: sectionTop(el) - 4, behavior: "smooth" });
    setActive(id);
  };

  const setLoad = (patch: Partial<LoadSettings>) => setP((p) => ({ ...p, load: clean({ ...p.load, ...patch }) }));
  const setOpt = (k: string, v: number | undefined) =>
    setP((p) => {
      const o = { ...p.options };
      if (v === undefined || Number.isNaN(v)) delete o[k];
      else o[k] = v;
      return { ...p, options: o };
    });

  const save = async (reload: boolean) => {
    setBusy(true);
    setStatus(null);
    try {
      await api.saveModelSettings(model.name, p);
      setSaved(p);
      await refreshModels();
      if (reload) {
        await api.unload(model.name);
        await api.load(model.name);
        setStatus({ kind: "ok", text: "Saved and reloaded." });
      } else {
        setStatus({ kind: "ok", text: loaded ? "Saved. The model picks these up the next time it loads." : "Saved." });
      }
    } catch (e: any) {
      setStatus({ kind: "err", text: e.message });
    } finally {
      setBusy(false);
    }
  };

  const saveAsVariant = async () => {
    const name = variant.trim();
    if (!name) return;
    setBusy(true);
    try {
      await api.create({ model: name, from: model.name });
      await api.saveModelSettings(name, p);
      await refreshModels();
      setStatus({ kind: "ok", text: `Created “${name}” with these settings. It shares this model's files, so it takes no extra disk.` });
      setVariant("");
      setVariantOpen(false);
    } catch (e: any) {
      setStatus({ kind: "err", text: e.message });
    } finally {
      setBusy(false);
    }
  };

  const plan = preview?.plan ?? null;
  const g = cfg;
  const o = p.options as Record<string, number | undefined>;
  const sampleDefault = (k: string) => num(dv.options[k]) ?? LLAMA_DEFAULTS[k];
  const effSpec = p.load.speculative ?? g?.speculative ?? "auto";
  const separateKv = p.load.cache_type_k !== p.load.cache_type_v;
  const [kvSplit, setKvSplit] = useState(separateKv);
  const activePreset = PRESETS.find((pr) => SAMPLING_KEYS.every((k) => o[k] === pr.values[k]))?.id ?? (SAMPLING_KEYS.every((k) => o[k] === dv.options[k]) ? "default" : "custom");

  return (
    <Query.Provider value={query.trim().toLowerCase()}>
      <div className="ms">
        <nav className="ms-nav">
          <div className="ms-search">
            <Search size={13} />
            <input placeholder="Find a setting" value={query} onChange={(e) => setQuery(e.target.value)} />
            {query && (
              <button className="icon-btn xs" onClick={() => setQuery("")} title="Clear">
                <X size={12} />
              </button>
            )}
          </div>
          {SECTIONS.filter((s) => !(mlx && s.id === "advanced")).map((s) => {
            const n = customisedIn(p, dv, s.id);
            return (
              <button key={s.id} className={`ms-nav-item ${active === s.id ? "on" : ""}`} onClick={() => jump(s.id)}>
                <s.icon size={15} />
                <span className="grow">{s.label}</span>
                {n > 0 && (
                  <span className="ms-count" title={`${n} changed from the default`}>
                    {n}
                  </span>
                )}
              </button>
            );
          })}
          <div className="grow" />
          <div className="ms-nav-note muted">
            <span className="ms-dot" /> marks a setting you've changed from the default.
          </div>
        </nav>

        <div className="ms-main" ref={scroller} onScroll={onScroll}>
          {/* ---------------- Memory & context ---------------- */}
          <Section id="memory" title="Memory & context" lead="How much the model can read at once, and what that costs in GPU memory.">
            {mlx ? (
              <>
                <Row label="Context window" hint="MLX grows its cache as the conversation grows, so there's no fixed window to set." keywords="ctx tokens">
                  <div className="ms-static">{maxCtx ? `Up to ${maxCtx.toLocaleString()} tokens` : "Grows as needed"}</div>
                </Row>
                <Row
                  label="KV cache precision"
                  hint="Fewer bits fit longer conversations in the same memory, at a small cost in quality."
                  keywords="kv bits quantize cache"
                  changed={ch("load.mlx_kv_bits")}
                  onReset={() => rs("load.mlx_kv_bits")}
                >
                  <Seg
                    value={p.load.mlx_kv_bits?.toString() ?? ""}
                    options={[
                      ["", "Full"],
                      ["8", "8-bit"],
                      ["4", "4-bit"],
                    ]}
                    onChange={(v) => setLoad({ mlx_kv_bits: v ? Number(v) : undefined })}
                  />
                </Row>
              </>
            ) : (
              <>
                <MemoryCard plan={plan} budget={preview?.memory_budget ?? info.cranium.memory_budget ?? 0} problem={preview?.problem ?? null} />
                <Row
                  label="Context window"
                  hint={
                    p.num_ctx
                      ? `Fixed at ${p.num_ctx.toLocaleString()} tokens.`
                      : g && g.default_ctx > 0
                        ? `Using the global default of ${g.default_ctx.toLocaleString()} tokens.`
                        : "Automatic picks the largest window that fits in GPU memory, up to the model's maximum."
                  }
                  keywords="ctx num_ctx tokens length"
                  changed={ch("num_ctx")}
                  onReset={() => rs("num_ctx")}
                  wide
                >
                  <ContextControl
                    value={p.num_ctx}
                    autoValue={plan?.ctx ?? (g && g.default_ctx > 0 ? g.default_ctx : undefined)}
                    max={maxCtx}
                    plan={plan}
                    budget={preview?.memory_budget ?? 0}
                    onChange={(v) => setP({ ...p, num_ctx: v })}
                  />
                </Row>
                <Row
                  label="KV cache precision"
                  hint={
                    plan?.cache_auto
                      ? `Automatic is using ${plan.cache_type}. Lower precision fits more context per GB.`
                      : "Lower precision fits more context per GB, at a small cost in quality."
                  }
                  keywords="cache_type_k cache_type_v quantize kv f16 q8_0 q4_0"
                  changed={ch("load.cache_type_k", "load.cache_type_v")}
                  onReset={() => {
                    rs("load.cache_type_k", "load.cache_type_v");
                    setKvSplit(false);
                  }}
                  wide
                >
                  {kvSplit ? (
                    <div className="ms-pair">
                      <label>
                        <span className="muted small">Keys</span>
                        <PlainSelect value={p.load.cache_type_k} auto="Automatic" options={CACHE_TYPES} onChange={(v) => setLoad({ cache_type_k: v })} />
                      </label>
                      <label>
                        <span className="muted small">Values</span>
                        <PlainSelect value={p.load.cache_type_v} auto="Automatic" options={CACHE_TYPES} onChange={(v) => setLoad({ cache_type_v: v })} />
                      </label>
                    </div>
                  ) : (
                    <Seg
                      value={p.load.cache_type_k ?? ""}
                      options={[
                        ["", "Automatic"],
                        ["f16", "f16"],
                        ["q8_0", "q8_0"],
                        ["q4_0", "q4_0"],
                      ]}
                      onChange={(v) => setLoad({ cache_type_k: v || undefined, cache_type_v: v || undefined })}
                    />
                  )}
                  <button className="link-btn small ms-under" onClick={() => setKvSplit(!kvSplit)}>
                    {kvSplit ? "Use one setting for both" : "Set keys and values separately"}
                  </button>
                </Row>
                <Row
                  label="Flash attention"
                  hint="Faster and lighter on memory. Required for a quantized value cache."
                  keywords="fa flash_attn"
                  changed={ch("load.flash_attn")}
                  onReset={() => rs("load.flash_attn")}
                >
                  <Seg
                    value={p.load.flash_attn ?? g?.flash_attn ?? "auto"}
                    options={[
                      ["auto", "Auto"],
                      ["on", "On"],
                      ["off", "Off"],
                    ]}
                    onChange={(v) => setLoad({ flash_attn: v })}
                  />
                </Row>
                <Row
                  label="Layers on the GPU"
                  hint={
                    f.layers
                      ? `All ${f.layers} layers is fastest. Move some to the CPU only if the model doesn't fit.`
                      : "All layers is fastest. Lower it only if the model doesn't fit."
                  }
                  keywords="gpu_layers ngl offload cpu"
                  changed={ch("load.gpu_layers")}
                  onReset={() => rs("load.gpu_layers")}
                  wide
                >
                  <LayersControl value={p.load.gpu_layers} layers={f.layers} global={g?.gpu_layers ?? 999} onChange={(v) => setLoad({ gpu_layers: v })} />
                </Row>
                {(f.experts > 0 || p.load.n_cpu_moe !== undefined) && (
                  <Row
                    label="Expert layers on the CPU"
                    hint="Keeps the experts of the first N layers in system RAM. Lets big mixture-of-experts models run on smaller GPUs, but slower."
                    keywords="moe n_cpu_moe experts"
                    changed={ch("load.n_cpu_moe")}
                    onReset={() => rs("load.n_cpu_moe")}
                    wide
                  >
                    <SliderNum
                      min={0}
                      max={f.layers || 64}
                      step={1}
                      value={p.load.n_cpu_moe}
                      fallback={0}
                      format={(v) => (v === 0 ? "None" : `${v} layers`)}
                      onChange={(v) => setLoad({ n_cpu_moe: v || undefined })}
                    />
                  </Row>
                )}
              </>
            )}
          </Section>

          {/* ---------------- Speed ---------------- */}
          <Section id="speed" title="Speed" lead="Ways to generate tokens faster.">
            {!mlx && (
              <Row
                label="Speculative decoding"
                hint="Guesses several tokens ahead and checks them in one step. Output is identical; only the speed changes."
                keywords="mtp ngram draft spec"
                changed={ch("load.speculative")}
                onReset={() => rs("load.speculative")}
                wide
              >
                <Cards
                  value={effSpec}
                  onChange={(v) => setLoad({ speculative: v })}
                  options={[
                    { id: "auto", title: "Auto", body: f.mtp ? "Uses this model's MTP heads." : "Uses MTP heads when a model has them." },
                    {
                      id: "mtp",
                      title: "MTP",
                      body: "The model's own draft heads. Biggest gains on code.",
                      badge: f.mtp ? { text: "Available", kind: "ok" } : { text: "Not in this model", kind: "muted" },
                    },
                    { id: "ngram", title: "N-gram", body: "Reuses text already in the conversation. Helps when editing long files." },
                    { id: "off", title: "Off", body: "Generate one token at a time." },
                  ]}
                />
              </Row>
            )}
            {!mlx && effSpec !== "off" && (
              <Row
                label="Draft length"
                hint="Tokens guessed per step. Longer drafts help when guesses are usually right."
                keywords="spec_draft_max draft tokens"
                changed={ch("load.spec_draft_max")}
                onReset={() => rs("load.spec_draft_max")}
                wide
              >
                <SliderNum min={1} max={16} step={1} value={p.load.spec_draft_max} placeholder="Auto" fallback={3} onChange={(v) => setLoad({ spec_draft_max: v })} />
              </Row>
            )}
            {!mlx ? (
              <>
                <Row
                  label="Parallel requests"
                  hint="How many requests run at once. They share the context window, so each gets a slice of it."
                  keywords="parallel slots np concurrency"
                  changed={ch("load.parallel")}
                  onReset={() => rs("load.parallel")}
                >
                  <Stepper value={p.load.parallel} fallback={g?.parallel ?? 1} min={1} max={64} onChange={(v) => setLoad({ parallel: v })} />
                </Row>
                <Row
                  label="Prompt batch size"
                  hint="Prompt tokens read per step. Larger reads long prompts faster but uses more memory."
                  keywords="batch_size ubatch micro-batch prompt processing"
                  changed={ch("load.batch_size", "load.ubatch_size")}
                  onReset={() => rs("load.batch_size", "load.ubatch_size")}
                  wide
                >
                  <div className="ms-pair">
                    <label>
                      <span className="muted small">Logical batch</span>
                      <NumSelect value={p.load.batch_size} auto="Default (2048)" options={BATCHES} onChange={(v) => setLoad({ batch_size: v })} />
                    </label>
                    <label>
                      <span className="muted small">Physical batch</span>
                      <NumSelect value={p.load.ubatch_size} auto="Default (512)" options={BATCHES} onChange={(v) => setLoad({ ubatch_size: v })} />
                    </label>
                  </div>
                </Row>
                <Row
                  label="Prompt cache"
                  hint="Keeps the processed prompt between requests, so a prompt that starts the same way only processes what's new."
                  keywords="cache_prompt prompt cache kv reuse"
                  changed={ch("load.cache_prompt")}
                  onReset={() => rs("load.cache_prompt")}
                >
                  <Switch on={p.load.cache_prompt ?? g?.cache_prompt ?? true} onChange={(v) => setLoad({ cache_prompt: v })} />
                </Row>
                {(p.load.cache_prompt ?? g?.cache_prompt ?? true) && (
                  <Row
                    label="Prompt cache reuse"
                    hint="Also reuses cached text that moved (an early message dropped or edited), when at least this many tokens match. Models that can't shift their cache ignore it."
                    keywords="cache_reuse kv shifting chunk"
                    changed={ch("load.cache_reuse")}
                    onReset={() => rs("load.cache_reuse")}
                  >
                    <select value={p.load.cache_reuse ?? ""} onChange={(e) => setLoad({ cache_reuse: e.target.value === "" ? undefined : Number(e.target.value) })}>
                      <option value="">Global setting ({(g?.cache_reuse ?? 256) > 0 ? `${g?.cache_reuse ?? 256} tokens` : "off"})</option>
                      <option value={0}>Off</option>
                      {[64, 128, 256, 512, 1024]
                        .concat(p.load.cache_reuse && ![64, 128, 256, 512, 1024].includes(p.load.cache_reuse) ? [p.load.cache_reuse] : [])
                        .sort((a, b) => a - b)
                        .map((n) => (
                          <option key={n} value={n}>
                            {n} tokens
                          </option>
                        ))}
                    </select>
                  </Row>
                )}
              </>
            ) : (
              <>
                <Row
                  label="Prefill step"
                  hint="Prompt tokens processed per step."
                  keywords="mlx_prefill_step prompt batch"
                  changed={ch("load.mlx_prefill_step")}
                  onReset={() => rs("load.mlx_prefill_step")}
                >
                  <NumSelect value={p.load.mlx_prefill_step} auto="Default (2048)" options={BATCHES} onChange={(v) => setLoad({ mlx_prefill_step: v })} />
                </Row>
                <Row
                  label="Longest response"
                  hint="The server's cap on tokens per reply when a request doesn't set one."
                  keywords="mlx_max_tokens max tokens"
                  changed={ch("load.mlx_max_tokens")}
                  onReset={() => rs("load.mlx_max_tokens")}
                >
                  <NumInput value={p.load.mlx_max_tokens} placeholder="32768" onChange={(v) => setLoad({ mlx_max_tokens: v })} />
                </Row>
              </>
            )}
          </Section>

          {/* ---------------- Sampling ---------------- */}
          <Section id="sampling" title="Sampling" lead="How the model picks each word. Apps can still override these per request.">
            <Row
              label="Thinking"
              hint={
                p.thinking === false
                  ? "Answers straight away, without reasoning first. Much faster for quick tasks like completions."
                  : p.thinking
                    ? "Reasons before every answer."
                    : "The model's own default. Reasoning models think first, which can take thousands of tokens."
              }
              keywords="thinking reasoning think enable_thinking fast"
              changed={ch("thinking")}
              onReset={() => rs("thinking")}
            >
              <Seg
                value={p.thinking === undefined ? "auto" : p.thinking ? "on" : "off"}
                options={[["auto", "Automatic"], ["on", "On"], ["off", "Off"]]}
                onChange={(v) => setP({ ...p, thinking: v === "auto" ? undefined : v === "on" })}
              />
            </Row>
            <Row label="Style" hint={PRESETS.find((x) => x.id === activePreset)?.hint ?? (activePreset === "default" ? "The values the model ships with." : "Your own mix. Pick a preset to start over.")} keywords="preset precise balanced creative" wide>
              <Seg
                value={activePreset}
                fill
                options={[["default", "Default"], ...PRESETS.map((x) => [x.id, x.label] as [string, string])]}
                onChange={(id) => {
                  if (id === "default") SAMPLING_KEYS.forEach((k) => setOpt(k, num(dv.options[k])));
                  const pr = PRESETS.find((x) => x.id === id);
                  if (pr) setP((p) => ({ ...p, options: { ...p.options, ...pr.values } }));
                }}
              />
            </Row>
            <SampleRow changed={ch("options.temperature")} onReset={() => rs("options.temperature")} k="temperature" label="Temperature" hint="Higher is more random. 0 always picks the likeliest word." min={0} max={2} step={0.05} o={o} def={sampleDefault} setOpt={setOpt} />
            <SampleRow changed={ch("options.top_p")} onReset={() => rs("options.top_p")} k="top_p" label="Top P" hint="Only consider the likeliest words that add up to this share." min={0} max={1} step={0.01} o={o} def={sampleDefault} setOpt={setOpt} />
            <SampleRow changed={ch("options.top_k")} onReset={() => rs("options.top_k")} k="top_k" label="Top K" hint="Only consider this many of the likeliest words. 0 turns it off." min={0} max={200} step={1} o={o} def={sampleDefault} setOpt={setOpt} />
            <SampleRow changed={ch("options.min_p")} onReset={() => rs("options.min_p")} k="min_p" label="Min P" hint="Drop words less than this fraction as likely as the top choice." min={0} max={1} step={0.01} o={o} def={sampleDefault} setOpt={setOpt} />
            <SampleRow changed={ch("options.repeat_penalty")} onReset={() => rs("options.repeat_penalty")} k="repeat_penalty" label="Repeat penalty" hint="Discourages repeating recent words. 1 turns it off." min={1} max={2} step={0.01} o={o} def={sampleDefault} setOpt={setOpt} />
            <SampleRow changed={ch("options.presence_penalty")} onReset={() => rs("options.presence_penalty")} k="presence_penalty" label="Presence penalty" hint="Nudges the model toward new topics. Helps some models that loop." min={0} max={2} step={0.1} o={o} def={sampleDefault} setOpt={setOpt} />
            <Row label="Longest response" hint="Stop after this many tokens." keywords="num_predict max tokens" changed={ch("options.num_predict")} onReset={() => rs("options.num_predict")}>
              <NumInput value={o.num_predict} placeholder="No limit" onChange={(v) => setOpt("num_predict", v)} />
            </Row>
            <Row label="Seed" hint="Set one to get the same answer to the same prompt every time." keywords="seed random reproducible" changed={ch("options.seed")} onReset={() => rs("options.seed")}>
              <NumInput value={o.seed} placeholder="Random" onChange={(v) => setOpt("seed", v)} />
            </Row>
          </Section>

          {/* ---------------- System prompt ---------------- */}
          <Section id="system" title="System prompt" lead="Instructions the model gets before every conversation that doesn't set its own.">
            <Row label="" keywords="system prompt instructions persona" changed={ch("system")} onReset={() => rs("system")} full>
              <textarea
                className="ms-system"
                rows={6}
                placeholder="e.g. You are a concise assistant. Answer in plain English."
                value={p.system ?? ""}
                onChange={(e) => setP({ ...p, system: e.target.value || undefined })}
              />
              {p.system && <div className="muted small right">≈ {Math.ceil(p.system.length / 4).toLocaleString()} tokens</div>}
            </Row>
          </Section>

          {/* ---------------- Idle unload ---------------- */}
          <Section id="lifecycle" title="Idle unload" lead="Frees GPU memory when the model hasn't been used for a while.">
            <Row
              label="Unload after"
              hint={g ? `The global default is ${keepAliveLabel(g.keep_alive_secs)}.` : undefined}
              keywords="keep_alive idle unload timeout"
              changed={ch("load.keep_alive_secs")}
              onReset={() => rs("load.keep_alive_secs")}
              wide
            >
              <Seg
                value={String(p.load.keep_alive_secs ?? g?.keep_alive_secs ?? "")}
                options={[60, 300, 900, 3600, -1].map((v) => [String(v), keepAliveShort(v)])}
                onChange={(v) => setLoad({ keep_alive_secs: Number(v) })}
              />
            </Row>
          </Section>

          {/* ---------------- Advanced ---------------- */}
          {!mlx && (
            <Section id="advanced" title="Advanced" lead="Rarely needed. Leave these alone unless you know you need them.">
              <Row
                label="Load mode"
                hint="mlock pins the weights in memory so the OS can't swap them out."
                keywords="mmap mlock load_mode dio"
                changed={ch("load.load_mode")}
                onReset={() => rs("load.load_mode")}
              >
                <PlainSelect value={p.load.load_mode} auto="Automatic (mmap)" options={["mmap", "mlock", "mmap+mlock", "none", "dio"]} onChange={(v) => setLoad({ load_mode: v })} />
              </Row>
              <Row
                label="CPU threads"
                hint="Only matters for layers left on the CPU."
                keywords="threads threads_batch cpu"
                changed={ch("load.threads", "load.threads_batch")}
                onReset={() => rs("load.threads", "load.threads_batch")}
                wide
              >
                <div className="ms-pair">
                  <label>
                    <span className="muted small">Generation</span>
                    <NumInput value={p.load.threads} placeholder="Automatic" onChange={(v) => setLoad({ threads: v })} />
                  </label>
                  <label>
                    <span className="muted small">Prompt</span>
                    <NumInput value={p.load.threads_batch} placeholder="Automatic" onChange={(v) => setLoad({ threads_batch: v })} />
                  </label>
                </div>
              </Row>
              <Row
                label="RoPE scaling"
                hint="Stretches the model past the context it was trained on."
                keywords="rope yarn linear freq base scale context extension"
                changed={ch(...ROPE)}
                onReset={() => rs(...ROPE)}
                wide
              >
                <Seg
                  value={p.load.rope_scaling ?? ""}
                  options={[
                    ["", "Model default"],
                    ["none", "None"],
                    ["linear", "Linear"],
                    ["yarn", "YaRN"],
                  ]}
                  onChange={(v) => setLoad({ rope_scaling: v || undefined })}
                />
                <div className="ms-trio">
                  <label>
                    <span className="muted small">Frequency base</span>
                    <NumInput value={p.load.rope_freq_base} placeholder="Model default" onChange={(v) => setLoad({ rope_freq_base: v })} />
                  </label>
                  <label>
                    <span className="muted small">Frequency scale</span>
                    <NumInput step="0.01" value={p.load.rope_freq_scale} placeholder="Model default" onChange={(v) => setLoad({ rope_freq_scale: v })} />
                  </label>
                  <label>
                    <span className="muted small">YaRN original context</span>
                    <NumInput value={p.load.yarn_orig_ctx} placeholder="Model default" onChange={(v) => setLoad({ yarn_orig_ctx: v })} />
                  </label>
                </div>
              </Row>
              <Row
                label="Full sliding-window cache"
                hint="Gives sliding-window layers a full-size cache. Uses more memory, but reuses long prompts better."
                keywords="swa_full sliding window"
                changed={ch("load.swa_full")}
                onReset={() => rs("load.swa_full")}
              >
                <Switch on={!!p.load.swa_full} onChange={(v) => setLoad({ swa_full: v || undefined })} />
              </Row>
              <Row
                label="Extra llama-server flags"
                hint="Passed straight to llama-server, after everything above."
                keywords="extra args flags command line"
                changed={ch("extra_args")}
                onReset={() => rs("extra_args")}
                full
              >
                <input
                  className="mono"
                  placeholder="e.g. --override-kv tokenizer.ggml.add_bos_token=bool:false"
                  value={(p.extra_args ?? []).join(" ")}
                  onChange={(e) => setP({ ...p, extra_args: e.target.value.trim() ? e.target.value.split(/\s+/) : [] })}
                />
              </Row>
            </Section>
          )}
          <div className="ms-nomatch muted">No settings match “{query}”.</div>
        </div>

        <footer className="ms-foot">
          {variantOpen ? (
            <div className="row gap grow">
              <CopyPlus size={15} className="muted" />
              <input
                autoFocus
                className="grow"
                placeholder="Name for the new variant, e.g. coder-32k"
                value={variant}
                onChange={(e) => setVariant(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") saveAsVariant();
                  if (e.key === "Escape") {
                    e.stopPropagation();
                    setVariantOpen(false);
                  }
                }}
              />
              <button className="btn ghost sm" onClick={() => setVariantOpen(false)}>
                Cancel
              </button>
              <button className="btn primary sm" disabled={!variant.trim() || busy} onClick={saveAsVariant}>
                Create variant
              </button>
            </div>
          ) : (
            <>
              <div className="grow ms-status">
                {status ? (
                  <span className={`small row gap4 ${status.kind === "err" ? "err" : "ok"}`}>
                    {status.kind === "err" ? <AlertTriangle size={13} /> : <Check size={13} />} {status.text}
                  </span>
                ) : dirty ? (
                  <span className="small muted">
                    <span className="ms-dot" /> {changes} unsaved change{changes === 1 ? "" : "s"}
                  </span>
                ) : (
                  <span className="small muted">Applied the next time the model loads.</span>
                )}
              </div>
              <button className="btn ghost sm" title="Make a copy of this model with these settings" onClick={() => setVariantOpen(true)}>
                <CopyPlus size={13} /> Save as variant
              </button>
              <button
                className="btn ghost sm"
                title="Put every setting back to the model's defaults"
                disabled={countChanges(dv, p) === 0}
                onClick={() => setP(dv)}
              >
                <RotateCcw size={13} /> Reset all
              </button>
              {dirty && (
                <button className="btn sm" onClick={() => setP(saved)}>
                  Discard
                </button>
              )}
              {loaded ? (
                <>
                  <button className="btn sm" disabled={!dirty || busy || !!preview?.problem} onClick={() => save(false)}>
                    Save
                  </button>
                  <button className="btn primary sm" disabled={!dirty || busy || !!preview?.problem} onClick={() => save(true)}>
                    Save and reload
                  </button>
                </>
              ) : (
                <button className="btn primary sm" disabled={!dirty || busy || !!preview?.problem} onClick={() => save(false)}>
                  Save
                </button>
              )}
            </>
          )}
        </footer>
      </div>
    </Query.Provider>
  );
}

/* ------------------------------------------------------------------ */
/* Pieces                                                              */
/* ------------------------------------------------------------------ */

function Section({ id, title, lead, children }: { id: SectionId; title: string; lead?: string; children: React.ReactNode }) {
  return (
    <section className="ms-sec" data-section={id}>
      <header>
        <h3>{title}</h3>
        {lead && <p className="muted small">{lead}</p>}
      </header>
      <div className="ms-rows">{children}</div>
    </section>
  );
}

/** One setting: label and explanation on the left, control on the right. */
function Row({
  label,
  hint,
  keywords,
  changed,
  onReset,
  wide,
  full,
  children,
}: {
  label: string;
  hint?: string;
  keywords?: string;
  changed?: boolean;
  onReset?: () => void;
  wide?: boolean;
  full?: boolean;
  children: React.ReactNode;
}) {
  const q = useContext(Query);
  if (q && !`${label} ${hint ?? ""} ${keywords ?? ""}`.toLowerCase().includes(q)) return null;
  return (
    <div className={`ms-row ${wide ? "wide" : ""} ${full ? "full" : ""} ${changed ? "changed" : ""}`}>
      {(label || hint) && (
        <div className="ms-label">
          <div className="row gap4">
            {changed && <span className="ms-dot" title="Changed from the default" />}
            <span className="strong">{label}</span>
            {changed && onReset && (
              <button className="ms-reset" title="Back to default" onClick={onReset}>
                <RotateCcw size={11} /> Default
              </button>
            )}
          </div>
          {hint && <div className="muted small">{hint}</div>}
        </div>
      )}
      {!label && !hint && changed && onReset && (
        <button className="ms-reset abs" title="Back to default" onClick={onReset}>
          <RotateCcw size={11} /> Default
        </button>
      )}
      <div className="ms-control">{children}</div>
    </div>
  );
}

function SampleRow({
  k,
  label,
  hint,
  min,
  max,
  step,
  o,
  def,
  setOpt,
  changed,
  onReset,
}: {
  changed: boolean;
  onReset: () => void;
  k: string;
  label: string;
  hint: string;
  min: number;
  max: number;
  step: number;
  o: Record<string, number | undefined>;
  def: (k: string) => number;
  setOpt: (k: string, v: number | undefined) => void;
}) {
  return (
    <Row label={label} hint={hint} keywords={k} changed={changed} onReset={onReset} wide>
      <SliderNum min={min} max={max} step={step} value={o[k]} fallback={def(k)} fallbackLabel="default" onChange={(v) => setOpt(k, v)} />
    </Row>
  );
}

/** Weights + KV cache against the GPU budget. */
function MemoryCard({ plan, budget, problem }: { plan: PlanPreview["plan"]; budget: number; problem: string | null }) {
  if (!plan) return <div className="ms-mem skeleton">Working out memory…</div>;
  const used = plan.weights_bytes + plan.kv_bytes;
  const scale = Math.max(budget, used) || 1;
  const over = budget > 0 && used > budget;
  return (
    <div className={`ms-mem ${over ? "over" : ""}`}>
      <div className="ms-mem-head">
        <div>
          <div className="ms-mem-big">{plan.ctx.toLocaleString()} tokens</div>
          <div className="muted small">{ctxWhy(plan)}</div>
        </div>
        <div className="right">
          <div className="ms-mem-big">{fmtBytes(used)}</div>
          <div className="muted small">{budget ? `of ${fmtBytes(budget)} GPU memory` : "GPU memory"}</div>
        </div>
      </div>
      <div className="ms-bar" role="img" aria-label={`Weights ${fmtBytes(plan.weights_bytes)}, KV cache ${fmtBytes(plan.kv_bytes)}, budget ${fmtBytes(budget)}`}>
        <div className="w" style={{ width: `${(plan.weights_bytes / scale) * 100}%` }} title={`Weights ${fmtBytes(plan.weights_bytes)}`} />
        <div className="kv" style={{ width: `${(plan.kv_bytes / scale) * 100}%` }} title={`KV cache ${fmtBytes(plan.kv_bytes)}`} />
        {over && <div className="limit" style={{ left: `${(budget / scale) * 100}%` }} />}
      </div>
      <div className="ms-legend small">
        <span>
          <i className="w" /> Weights <b>{fmtBytes(plan.weights_bytes)}</b>
        </span>
        <span>
          <i className="kv" /> KV cache <b>{fmtBytes(plan.kv_bytes)}</b> <span className="muted">({plan.cache_type})</span>
        </span>
        {budget > 0 && (
          <span>
            <i className="free" /> {over ? "Over by" : "Free"} <b>{fmtBytes(Math.abs(budget - used))}</b>
          </span>
        )}
      </div>
      {problem && (
        <div className="small err row gap4">
          <AlertTriangle size={13} /> {problem}
        </div>
      )}
    </div>
  );
}

/** A log-scale slider over powers of two, plus Automatic. */
function ContextControl({
  value,
  autoValue,
  max,
  plan,
  budget,
  onChange,
}: {
  value?: number;
  autoValue?: number;
  max: number;
  plan: PlanPreview["plan"];
  budget: number;
  onChange: (v: number | undefined) => void;
}) {
  const top = max || 262144;
  const stops = useMemo(() => {
    const s: number[] = [];
    for (let n = 2048; n < top; n *= 2) s.push(n);
    s.push(top);
    return s;
  }, [top]);
  const shown = value ?? autoValue ?? stops[Math.min(3, stops.length - 1)];
  const idx = stops.reduce((best, n, i) => (Math.abs(Math.log2(n) - Math.log2(shown)) < Math.abs(Math.log2(stops[best]) - Math.log2(shown)) ? i : best), 0);

  // Roughly where the KV cache stops fitting, for shading the track.
  let fitIdx = stops.length - 1;
  if (plan && budget > 0 && plan.ctx > 0 && plan.kv_bytes > 0) {
    const perTok = plan.kv_bytes / plan.ctx;
    const fits = (budget - plan.weights_bytes) / perTok;
    const i = stops.findIndex((n) => n > fits);
    if (i >= 0) fitIdx = i - 1;
  }
  const pct = (i: number) => (stops.length > 1 ? (i / (stops.length - 1)) * 100 : 0);
  const fitPct = fitIdx < stops.length - 1 ? pct(Math.max(fitIdx, 0) + 0.5) : 100;

  return (
    <div className="ms-ctx">
      <div className="row gap">
        <Seg
          value={value === undefined ? "auto" : "fixed"}
          options={[
            ["auto", "Automatic"],
            ["fixed", "Fixed"],
          ]}
          onChange={(v) => onChange(v === "auto" ? undefined : stops[idx])}
        />
        <div className="grow" />
        <span className={`ms-val ${value === undefined ? "dim" : ""}`}>{shown.toLocaleString()}</span>
      </div>
      <div className="ms-slider-wrap">
        <input
          type="range"
          className={`ms-range ${value === undefined ? "dim" : ""}`}
          min={0}
          max={stops.length - 1}
          step={1}
          value={idx}
          style={{ ["--fill" as any]: `${pct(idx)}%`, ["--fit" as any]: `${fitPct}%` }}
          onChange={(e) => onChange(stops[Number(e.target.value)])}
          aria-label="Context window"
        />
        <div className="ms-ticks">
          {stops.map((n, i) => (
            <span key={n} style={{ left: `${pct(i)}%` }} className={i > fitIdx ? "nofit" : ""}>
              {fmtTok(n)}
            </span>
          ))}
        </div>
      </div>
      {fitIdx < stops.length - 1 && <div className="muted small">The shaded end of the track won't fit in GPU memory with this cache precision.</div>}
    </div>
  );
}

function LayersControl({ value, layers, global, onChange }: { value?: number; layers: number; global: number; onChange: (v: number | undefined) => void }) {
  const all = value === undefined ? global >= 999 || (layers > 0 && global >= layers) : value >= 999 || (layers > 0 && value >= layers);
  const cur = value ?? global;
  return (
    <div className="ms-ctx">
      <Seg
        value={all ? "all" : "some"}
        options={[
          ["all", "All layers"],
          ["some", "Some layers"],
        ]}
        onChange={(v) => onChange(v === "all" ? undefined : Math.max(0, (layers || 32) - 4))}
      />
      {!all && (
        <SliderNum
          min={0}
          max={layers || 128}
          step={1}
          value={Math.min(cur, layers || 128)}
          fallback={layers || 0}
          format={(v) => (layers ? `${v} of ${layers}` : String(v))}
          onChange={(v) => onChange(v)}
        />
      )}
    </div>
  );
}

/** Slider + number box. Unset shows the default, dimmed, and dragging sets it. */
function SliderNum({
  min,
  max,
  step,
  value,
  fallback,
  fallbackLabel,
  placeholder,
  format,
  onChange,
}: {
  placeholder?: string;
  min: number;
  max: number;
  step: number;
  value?: number;
  fallback: number;
  fallbackLabel?: string;
  format?: (v: number) => string;
  onChange: (v: number | undefined) => void;
}) {
  const shown = value ?? fallback;
  const pct = ((Math.min(Math.max(shown, min), max) - min) / (max - min)) * 100;
  return (
    <div className="ms-slidernum">
      <input
        type="range"
        className={`ms-range ${value === undefined ? "dim" : ""}`}
        min={min}
        max={max}
        step={step}
        value={Math.min(Math.max(shown, min), max)}
        style={{ ["--fill" as any]: `${pct}%`, ["--fit" as any]: "100%" }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {format ? (
        <span className={`ms-val ${value === undefined ? "dim" : ""}`}>{format(shown)}</span>
      ) : (
        <div className="ms-num">
          <NumInput step={String(step)} value={value} placeholder={placeholder ?? String(fallback)} onChange={onChange} />
          {value === undefined && fallbackLabel && <span className="ms-num-tag">{fallbackLabel}</span>}
        </div>
      )}
    </div>
  );
}

function Seg({ value, options, fill, onChange }: { value: string; options: [string, string][]; fill?: boolean; onChange: (v: string) => void }) {
  return (
    <div className={`seg ms-seg ${fill ? "fill" : ""}`} role="radiogroup">
      {options.map(([v, label]) => (
        <button key={v} role="radio" aria-checked={value === v} className={value === v ? "on" : ""} onClick={() => onChange(v)}>
          {label}
        </button>
      ))}
    </div>
  );
}

function Cards({
  value,
  options,
  onChange,
}: {
  value: string;
  options: { id: string; title: string; body: string; badge?: { text: string; kind: "ok" | "muted" } }[];
  onChange: (v: string) => void;
}) {
  return (
    <div className="ms-cards" role="radiogroup">
      {options.map((o) => (
        <button key={o.id} role="radio" aria-checked={value === o.id} className={`ms-card ${value === o.id ? "on" : ""}`} onClick={() => onChange(o.id)}>
          <span className="row between gap4">
            <span className="strong">{o.title}</span>
            {o.badge && <span className={`ms-badge ${o.badge.kind}`}>{o.badge.text}</span>}
          </span>
          <span className="muted small">{o.body}</span>
        </button>
      ))}
    </div>
  );
}

function Stepper({ value, fallback, min, max, onChange }: { value?: number; fallback: number; min: number; max: number; onChange: (v: number | undefined) => void }) {
  const cur = value ?? fallback;
  return (
    <div className="ms-stepper">
      <button disabled={cur <= min} onClick={() => onChange(Math.max(min, cur - 1))} aria-label="Fewer">
        −
      </button>
      <span className={value === undefined ? "dim" : ""}>{cur}</span>
      <button disabled={cur >= max} onClick={() => onChange(Math.min(max, cur + 1))} aria-label="More">
        +
      </button>
    </div>
  );
}

function Switch({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return <button role="switch" aria-checked={on} className={`ms-switch ${on ? "on" : ""}`} onClick={() => onChange(!on)} />;
}

function PlainSelect({ value, auto, options, onChange }: { value?: string; auto: string; options: string[]; onChange: (v: string | undefined) => void }) {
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

function NumSelect({ value, auto, options, onChange }: { value?: number; auto: string; options: number[]; onChange: (v: number | undefined) => void }) {
  const opts = value !== undefined && !options.includes(value) ? [...options, value].sort((a, b) => a - b) : options;
  return (
    <select value={value ?? ""} onChange={(e) => onChange(e.target.value === "" ? undefined : Number(e.target.value))}>
      <option value="">{auto}</option>
      {opts.map((o) => (
        <option key={o} value={o}>
          {o.toLocaleString()}
        </option>
      ))}
    </select>
  );
}

function NumInput({ value, placeholder, step, onChange }: { value?: number; placeholder?: string; step?: string; onChange: (v: number | undefined) => void }) {
  const [text, setText] = useState(value?.toString() ?? "");
  useEffect(() => {
    if (text.trim() === "" ? value !== undefined : Number(text) !== value) setText(value?.toString() ?? "");
  }, [value]);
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

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function normalize(p: ModelParams): ModelParams {
  return { num_ctx: p.num_ctx || undefined, system: p.system || undefined, thinking: p.thinking ?? undefined, options: clean(p.options ?? {}), extra_args: p.extra_args ?? [], load: clean(p.load ?? {}) };
}

/** Read a setting by path: "num_ctx", "system", "extra_args", "load.x", "options.x". */
function get(p: ModelParams, path: string): unknown {
  const [a, b] = path.split(".", 2);
  const v = (p as Record<string, any>)[a];
  return b ? v?.[b] : v;
}

function put(p: ModelParams, path: string, v: unknown): ModelParams {
  const [a, b] = path.split(".", 2);
  if (!b) return { ...p, [a]: a === "extra_args" ? ((v as string[]) ?? []) : v };
  const inner = { ...(p as Record<string, any>)[a] };
  if (v === undefined) delete inner[b];
  else inner[b] = v;
  return { ...p, [a]: inner };
}

function same(a: unknown, b: unknown) {
  if (Array.isArray(a) || Array.isArray(b)) return JSON.stringify(a ?? []) === JSON.stringify(b ?? []);
  return a === b || (a == null && b == null);
}

function num(v: unknown): number | undefined {
  return typeof v === "number" ? v : undefined;
}

/** How many individual settings differ between two param sets. */
function countChanges(a: ModelParams, b: ModelParams): number {
  let n = 0;
  if ((a.num_ctx ?? null) !== (b.num_ctx ?? null)) n++;
  if ((a.system ?? "") !== (b.system ?? "")) n++;
  if ((a.thinking ?? null) !== (b.thinking ?? null)) n++;
  if ((a.extra_args ?? []).join(" ") !== (b.extra_args ?? []).join(" ")) n++;
  for (const [x, y] of [
    [a.options, b.options],
    [a.load, b.load],
  ] as Record<string, unknown>[][]) {
    for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) if (!same(x[k], y[k])) n++;
  }
  return n;
}

/** Drop unset keys so comparisons are stable. */
function clean<T extends object>(o: T): T {
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "" && !Number.isNaN(v))) as T;
}

/** Why the context is this size, in words (the engine's reason repeats numbers shown elsewhere). */
function ctxWhy(plan: NonNullable<PlanPreview["plan"]>) {
  const max = plan.model_max ? ` The model supports up to ${plan.model_max.toLocaleString()}.` : "";
  if (!plan.auto) return plan.reason.includes("couldn't") ? "Fallback size: couldn't work out this model's cache size." : `A fixed size.${plan.ctx < plan.model_max ? max : ""}`;
  if (plan.model_max && plan.ctx >= plan.model_max) return "Automatic: the model's full context window.";
  if (plan.reason.includes("auto limit")) return `Automatic, capped by the limit in Settings.${max}`;
  if (plan.reason.includes("fit in memory")) return `Automatic: the most that fits in GPU memory.${max}`;
  return plan.reason;
}

function fmtTok(n: number) {
  if (n >= 1048576 && n % 1048576 === 0) return `${n / 1048576}M`;
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`;
  return `${Math.round(n / 1000)}K`;
}

function keepAliveShort(s: number) {
  if (s < 0) return "Never";
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${s / 60} min`;
  return `${s / 3600} h`;
}

function keepAliveLabel(s: number) {
  if (s < 0) return "never";
  if (s < 60) return `${s} seconds`;
  if (s < 3600) return `${s / 60} minute${s === 60 ? "" : "s"}`;
  return `${s / 3600} hour${s === 3600 ? "" : "s"}`;
}
