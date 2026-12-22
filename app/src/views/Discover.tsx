import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDownUp,
  Brain,
  Check,
  Code2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  Eye,
  Flame,
  Heart,
  Layers,
  Lock,
  MessageSquare,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { View } from "../App";
import { HfModel, RepoFiles, Variant, api, fmtAgo, fmtBytes, fmtCount, fmtCtx, fmtParams } from "../api";
import ConfirmButton from "../components/ConfirmButton";
import { renderCard } from "../markdown";
import { Pull, cancelPull, isActive, newChat, pausePull, pullModel, useStore } from "../store";

type Category = "all" | "chat" | "vision" | "code" | "reasoning" | "moe" | "embedding";
type SizeBucket = "any" | "tiny" | "small" | "medium" | "large";

const CATEGORIES: { id: Category; label: string; icon?: React.ReactNode }[] = [
  { id: "all", label: "All" },
  { id: "chat", label: "Chat", icon: <MessageSquare size={12} /> },
  { id: "vision", label: "Vision", icon: <Eye size={12} /> },
  { id: "code", label: "Code", icon: <Code2 size={12} /> },
  { id: "reasoning", label: "Reasoning", icon: <Brain size={12} /> },
  { id: "moe", label: "Mixture of experts", icon: <Layers size={12} /> },
  { id: "embedding", label: "Embeddings", icon: <Sparkles size={12} /> },
];
/** Categories that map onto a Hugging Face pipeline tag; the rest filter locally. */
const TASK_OF: Partial<Record<Category, string>> = {
  chat: "text-generation",
  vision: "image-text-to-text",
  embedding: "feature-extraction",
};
const SIZES: { id: SizeBucket; label: string; min: number; max: number }[] = [
  { id: "any", label: "Any size", min: 0, max: Infinity },
  { id: "tiny", label: "Up to 4B", min: 0, max: 4.5e9 },
  { id: "small", label: "4B – 14B", min: 4.5e9, max: 15e9 },
  { id: "medium", label: "14B – 40B", min: 15e9, max: 42e9 },
  { id: "large", label: "Over 40B", min: 42e9, max: Infinity },
];
const SORTS = [
  { id: "trending", label: "Trending" },
  { id: "downloads", label: "Most downloaded" },
  { id: "likes", label: "Most liked" },
  { id: "updated", label: "Recently updated" },
  { id: "created", label: "Newest" },
];
const PUBLISHERS: Record<string, string[]> = {
  gguf: ["unsloth", "bartowski", "ggml-org", "lmstudio-community", "Qwen", "google", "mradermacher", "MaziyarPanahi"],
  mlx: ["mlx-community", "lmstudio-community", "unsloth", "NexVeridian", "Qwen"],
};

/** Tasks Cranium can run (text in, text out — optionally with images). */
const RUNNABLE_TASKS = new Set(["", "text-generation", "image-text-to-text", "feature-extraction", "sentence-similarity", "text2text-generation", "any-to-any", "conversational"]);
const runnable = (m: HfModel) => RUNNABLE_TASKS.has(m.task ?? "") && !m.flags.includes("audio");

/** "35B-A3B" → 35e9; "135M" → 135e6. */
function labelParams(l: string | null): number | null {
  const m = l?.match(/^(\d+(?:\.\d+)?)([BM])/i);
  if (!m) return null;
  return parseFloat(m[1]) * (m[2].toUpperCase() === "B" ? 1e9 : 1e6);
}
const paramsOf = (m: HfModel) => m.params ?? labelParams(m.size_label);

/** Rough memory for a ~4.5-bit quant with a modest context. */
function estimateNeed(m: HfModel): number | null {
  const p = paramsOf(m);
  if (!p) return null;
  const bits = m.format === "mlx" ? (parseInt(m.id.match(/(\d)-?bit/i)?.[1] ?? "4") || 4) + 0.5 : 4.8;
  return (p * bits) / 8 * 1.05 + 1.5e9;
}

type Fit = "good" | "tight" | "bad" | "";
function fitOf(need: number | null, budget: number): Fit {
  if (!need || !budget) return "";
  return need < budget * 0.7 ? "good" : need <= budget ? "tight" : "bad";
}
const FIT_LABEL: Record<Exclude<Fit, "">, string> = { good: "fits comfortably", tight: "tight fit", bad: "too large" };

export default function Discover({ go }: { go: (v: View) => void }) {
  const [q, setQ] = useState("");
  const [format, setFormat] = useState<"gguf" | "mlx">("gguf");
  const [category, setCategory] = useState<Category>("all");
  const [size, setSize] = useState<SizeBucket>("any");
  const [fitsOnly, setFitsOnly] = useState(false);
  const [sort, setSort] = useState("trending");
  const [author, setAuthor] = useState("");

  const [results, setResults] = useState<HfModel[]>([]);
  const [next, setNext] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [budget, setBudget] = useState(0);
  const [mlxOk, setMlxOk] = useState<{ supported: boolean; installed: boolean }>({ supported: false, installed: false });
  const [gpuKind, setGpuKind] = useState("system");
  const gen = useRef(0);
  /** Pages fetched for the current query; auto-loading stops after a few. */
  const [pages, setPages] = useState(0);
  const AUTO_PAGES = 6;
  const sentinel = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api
      .config()
      .then((c) => {
        setBudget(c.memory?.budget ?? (c.system_memory ?? 0) * 0.75);
        setGpuKind(c.memory?.kind ?? "system");
        setMlxOk({ supported: !!c.mlx?.supported, installed: !!c.mlx?.server });
      })
      .catch(() => {});
  }, []);

  const direct = q.trim().replace(/^https?:\/\/(huggingface\.co|hf\.co)\//, "").replace(/^hf\.co\//, "").replace(/\/(tree|blob)\/.*$/, "");
  const isRepoId = /^[\w.-]+\/[\w.-]+$/.test(direct);

  const query = useMemo(
    () => ({ q: isRepoId ? direct.split("/")[1] : q.trim(), format, sort, task: TASK_OF[category], author: author || undefined, limit: 40 }),
    [q, isRepoId, direct, format, sort, category, author],
  );

  const fetchPage = async (cursor: string | null, g: number) => {
    setLoading(true);
    setError(null);
    try {
      const page = await api.explore({ ...query, cursor: cursor ?? undefined });
      if (g !== gen.current) return;
      setResults((r) => (cursor ? [...r, ...page.results.filter((x) => !r.some((y) => y.id === x.id))] : page.results));
      setNext(page.next);
      setPages((p) => (cursor ? p + 1 : 1));
    } catch (e: any) {
      if (g === gen.current) setError(e.message);
    } finally {
      if (g === gen.current) setLoading(false);
    }
  };

  // New query → first page (debounced while typing).
  useEffect(() => {
    const g = ++gen.current;
    setNext(null);
    const t = setTimeout(() => fetchPage(null, g), q ? 300 : 0);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query]);

  const visible = useMemo(
    () =>
      results.filter((m) => {
        if (!runnable(m)) return false;
        if (["code", "reasoning", "moe"].includes(category) && !m.flags.includes(category)) return false;
        const p = paramsOf(m);
        const b = SIZES.find((s) => s.id === size)!;
        if (size !== "any" && (p === null || p < b.min || p >= b.max)) return false;
        if (fitsOnly && fitOf(estimateNeed(m), budget) === "bad") return false;
        return true;
      }),
    [results, category, size, fitsOnly, budget],
  );
  const localFilter = ["code", "reasoning", "moe"].includes(category) || size !== "any" || fitsOnly;
  /** Results Hugging Face returned that Cranium can't run (image, audio, video…). */
  const unsupported = useMemo(() => results.filter((m) => !runnable(m)), [results]);
  const directHit = isRepoId ? results.find((r) => r.id.toLowerCase() === direct.toLowerCase()) : undefined;
  const directUnsupported = directHit && !runnable(directHit) ? directHit : undefined;

  // Infinite scroll, and keep fetching while local filters leave the list short.
  useEffect(() => {
    const el = sentinel.current;
    if (!el || !next || pages >= AUTO_PAGES) return;
    const obs = new IntersectionObserver((entries) => {
      if (entries[0].isIntersecting && !loading) fetchPage(next, gen.current);
    });
    obs.observe(el);
    return () => obs.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [next, loading, visible.length, pages]);

  const reset = () => {
    setQ("");
    setCategory("all");
    setSize("any");
    setFitsOnly(false);
    setAuthor("");
    setSort("trending");
  };
  const filtered = q || author || category !== "all" || size !== "any" || fitsOnly || sort !== "trending";

  return (
    <div className="split">
      <div className="page">
        <header className="page-head" data-tauri-drag-region>
          <h1>Discover</h1>
          <p className="muted">
            Browse Hugging Face for {format === "mlx" ? "MLX models (Apple Silicon)" : "GGUF models"}. Cranium checks each one against your
            GPU memory before you download.
          </p>
          <div className="search-box big">
            <Search size={16} />
            <input
              autoFocus
              placeholder="Search models, or paste a Hugging Face link…"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && isRepoId && setSelected(direct)}
            />
            {loading && <span className="spinner" />}
            {q && (
              <button className="icon-btn" onClick={() => setQ("")} title="Clear">
                <X size={14} />
              </button>
            )}
          </div>
        </header>

        <div className="hf-filters">
          <div className="row gap wrap">
            <div className="seg">
              <button className={format === "gguf" ? "on" : ""} onClick={() => setFormat("gguf")} title="llama.cpp models — run everywhere">
                GGUF
              </button>
              <button
                className={format === "mlx" ? "on" : ""}
                onClick={() => setFormat("mlx")}
                disabled={!mlxOk.supported}
                title={mlxOk.supported ? "Apple MLX models — run on mlx-lm" : "MLX needs an Apple Silicon Mac"}
              >
                MLX
              </button>
            </div>
            {CATEGORIES.map((c) => (
              <button key={c.id} className={`chip ${category === c.id ? "on" : ""}`} onClick={() => setCategory(c.id)}>
                {c.icon}
                {c.label}
              </button>
            ))}
          </div>
          <div className="row gap wrap">
            <select value={size} onChange={(e) => setSize(e.target.value as SizeBucket)} className="sm-select">
              {SIZES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
            <label className="row gap4 small chip-check">
              <input type="checkbox" checked={fitsOnly} onChange={(e) => setFitsOnly(e.target.checked)} />
              Fits my {gpuKind === "system" ? "machine" : "GPU"}{budget ? ` (${fmtBytes(budget)})` : ""}
            </label>
            <span className="grow" />
            <ArrowDownUp size={13} className="muted" />
            <select value={sort} onChange={(e) => setSort(e.target.value)} className="sm-select">
              {SORTS.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>
          <div className="row gap wrap small">
            <span className="muted">Publishers:</span>
            {PUBLISHERS[format].map((p) => (
              <button key={p} className={`chip sm ${author === p ? "on" : ""}`} onClick={() => setAuthor(author === p ? "" : p)}>
                {p}
              </button>
            ))}
            {author && !PUBLISHERS[format].includes(author) && (
              <button className="chip sm on" onClick={() => setAuthor("")}>
                {author} <X size={11} />
              </button>
            )}
            {filtered && (
              <button className="link-btn small" onClick={reset}>
                Reset filters
              </button>
            )}
          </div>
        </div>

        <DownloadsTray go={go} />
        {error && <div className="banner err">{error}</div>}

        {directUnsupported && (
          <div className="banner warn">
            {directUnsupported.id} is {directUnsupported.task ? `a ${directUnsupported.task} model` : "not a text model"}. Cranium runs text and
            vision-language models only, so it can't run this one.
          </div>
        )}
        {isRepoId && !directHit && (
          <button className="list-row hf-row direct" onClick={() => setSelected(direct)}>
            <ExternalLink size={14} />
            <div className="grow">
              <div className="strong">Open {direct}</div>
              <div className="muted small">Go straight to this repository</div>
            </div>
          </button>
        )}

        <h3 className="section-title row gap4">
          {!filtered && <Flame size={14} className="accent-text" />}
          {!filtered ? "Trending now" : q ? `Results for “${q}”` : "Models"}
          <span className="muted small" style={{ fontWeight: 400 }}>
            {visible.length > 0 && `· ${visible.length}${next ? "+" : ""}`}
          </span>
        </h3>
        <div className="list">
          {visible.map((m) => (
            <ResultRow
              key={m.id}
              m={m}
              on={selected === m.id}
              budget={budget}
              onOpen={() => setSelected(m.id)}
              onAuthor={() => setAuthor(m.author)}
            />
          ))}
          {!loading && visible.length === 0 && (
            <div className="muted pad">
              {results.length && unsupported.length === results.length
                ? "Every match is an image, audio or video model, which Cranium can't run."
                : results.length && localFilter
                  ? "Nothing here matches these filters yet."
                  : `No ${format.toUpperCase()} models found.`}
              {filtered && (
                <>
                  {" "}
                  <button className="link-btn" onClick={reset}>
                    Reset filters
                  </button>
                </>
              )}
            </div>
          )}
        </div>
        <div ref={sentinel} className="pad muted small center">
          {loading && results.length > 0 ? (
            "Loading more…"
          ) : next && pages >= AUTO_PAGES ? (
            <button className="btn sm" onClick={() => fetchPage(next, gen.current)}>
              Load more
            </button>
          ) : next ? (
            ""
          ) : results.length ? (
            visible.length > 0 && unsupported.length > 0 ? (
              `That's everything. ${unsupported.length} image, audio or video model${unsupported.length === 1 ? "" : "s"} hidden — Cranium can't run those.`
            ) : (
              "That's everything."
            )
          ) : (
            ""
          )}
        </div>
      </div>
      {selected && (
        <RepoPanel
          key={selected}
          repo={selected}
          mlx={mlxOk}
          onClose={() => setSelected(null)}
          onOpen={setSelected}
          onAuthor={(a) => setAuthor(a)}
          go={go}
        />
      )}
    </div>
  );
}

function Flags({ flags }: { flags: string[] }) {
  const label: Record<string, string> = { vision: "vision", code: "code", reasoning: "reasoning", moe: "MoE", embedding: "embedding", audio: "audio" };
  return (
    <>
      {flags.map((f) => (
        <span key={f} className={`cap flag-${f}`}>
          {label[f] ?? f}
        </span>
      ))}
    </>
  );
}

function ResultRow({ m, on, budget, onOpen, onAuthor }: { m: HfModel; on: boolean; budget: number; onOpen: () => void; onAuthor: () => void }) {
  const fit = fitOf(estimateNeed(m), budget);
  const name = m.id.split("/")[1];
  const size = m.size_label ?? fmtParams(m.params);
  return (
    <div className={`list-row hf-row ${on ? "on" : ""}`} onClick={onOpen} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && onOpen()}>
      <div className="grow" style={{ minWidth: 0 }}>
        <div className="row gap4 wrap">
          <span className="strong ellipsis">{name}</span>
          {m.gated && <Lock size={12} className="muted" aria-label="gated" />}
        </div>
        <div className="row gap wrap small hf-meta">
          <button
            className="link-btn muted"
            onClick={(e) => {
              e.stopPropagation();
              onAuthor();
            }}
            title={`More from ${m.author}`}
          >
            {m.author}
          </button>
          {size && <span className="muted">{size}</span>}
          {m.context_length ? <span className="muted">{fmtCtx(m.context_length)} context</span> : null}
          {m.architecture && <span className="muted mono">{m.architecture}</span>}
          {m.last_modified && <span className="muted">updated {fmtAgo(m.last_modified)}</span>}
          <Flags flags={m.flags} />
        </div>
      </div>
      {fit && <span className={`fit-dot ${fit}`} title={`Estimated at ~4-bit: ${FIT_LABEL[fit]}`} />}
      <span className="muted small row gap4 stat" title="Downloads (30 days)">
        <Download size={12} /> {fmtCount(m.downloads)}
      </span>
      <span className="muted small row gap4 stat" title="Likes">
        <Heart size={12} /> {fmtCount(m.likes)}
      </span>
    </div>
  );
}

type Tab = "files" | "card" | "details" | "versions";

function RepoPanel({
  repo,
  mlx,
  onClose,
  onOpen,
  onAuthor,
  go,
}: {
  repo: string;
  mlx: { supported: boolean; installed: boolean };
  onClose: () => void;
  onOpen: (repo: string) => void;
  onAuthor: (a: string) => void;
  go: (v: View) => void;
}) {
  const [tab, setTab] = useState<Tab>("files");
  const [info, setInfo] = useState<HfModel | null>(null);
  const [files, setFiles] = useState<RepoFiles | null>(null);
  const [error, setError] = useState<string | null>(null);
  const models = useStore((s) => s.models);

  useEffect(() => {
    api.hfModel(repo).then(setInfo).catch(() => {});
  }, [repo]);
  useEffect(() => {
    setError(null);
    api
      .variants(repo)
      .then(setFiles)
      .catch((e) => setError(e.message));
  }, [repo, models.length]);

  return (
    <aside className="side-panel hf-panel">
      <div className="side-head">
        <div style={{ minWidth: 0 }}>
          <h3>{repo.split("/")[1]}</h3>
          <div className="row gap small wrap">
            <button className="link-btn muted" onClick={() => onAuthor(repo.split("/")[0])}>
              {repo.split("/")[0]}
            </button>
            <a className="muted row gap4" href={`https://huggingface.co/${repo}`} target="_blank" rel="noreferrer">
              Hugging Face <ExternalLink size={11} />
            </a>
          </div>
        </div>
        <button className="icon-btn" onClick={onClose}>
          <X size={16} />
        </button>
      </div>

      {info && (
        <div className="row gap wrap small hf-stats">
          <span className="row gap4" title="Downloads (30 days)">
            <Download size={12} /> {fmtCount(info.downloads)}
          </span>
          <span className="row gap4">
            <Heart size={12} /> {fmtCount(info.likes)}
          </span>
          {info.last_modified && <span className="muted">updated {fmtAgo(info.last_modified)}</span>}
          {info.license && <span className="cap">{info.license}</span>}
          <Flags flags={info.flags} />
        </div>
      )}
      {info?.gated && (
        <div className="banner warn">
          <Lock size={14} /> This model is gated. Accept its terms on Hugging Face, then add your access token in Settings.
        </div>
      )}

      <div className="tabs">
        {(["files", "card", "details", "versions"] as Tab[]).map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {t === "card" ? "Model card" : t === "versions" ? "Other versions" : t}
          </button>
        ))}
      </div>

      {tab === "files" && <FilesTab files={files} error={error} mlx={mlx} go={go} />}
      {tab === "card" && <CardTab repo={repo} info={info} />}
      {tab === "details" && <DetailsTab info={info} files={files} />}
      {tab === "versions" && <VersionsTab repo={repo} info={info} mlx={mlx.supported} onOpen={onOpen} />}
    </aside>
  );
}

function quality(bits: number | null): { label: string; level: number } | null {
  if (!bits) return null;
  const tiers: [number, string][] = [
    [2.5, "very low quality"],
    [3.5, "low quality"],
    [4.2, "decent"],
    [5, "balanced"],
    [6, "high quality"],
    [7.5, "very high quality"],
    [10, "near lossless"],
    [Infinity, "full precision"],
  ];
  const i = tiers.findIndex(([max]) => bits < max);
  return { label: tiers[i][1], level: i };
}

function FilesTab({
  files,
  error,
  mlx,
  go,
}: {
  files: RepoFiles | null;
  error: string | null;
  mlx: { supported: boolean; installed: boolean };
  go: (v: View) => void;
}) {
  const pulls = useStore((s) => s.pulls);
  const [fitsOnly, setFitsOnly] = useState(false);
  const [copied, setCopied] = useState<string | null>(null);

  if (error) return <div className="banner err">{error}</div>;
  if (!files) return <div className="muted pad">Reading files and checking memory…</div>;

  const rec = files.variants.find((v) => v.default);
  const list = [...files.variants].filter((v) => !fitsOnly || v.fits).sort((a, b) => a.size - b.size);
  const largestFit = [...files.variants].filter((v) => v.fits).sort((a, b) => b.size - a.size)[0];
  const copy = (v: Variant) => {
    navigator.clipboard?.writeText(`cranium pull ${v.name}`);
    setCopied(v.name);
    setTimeout(() => setCopied(null), 1500);
  };

  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="mem-summary small">
        <Cpu size={14} />
        <span>
          A model can get about <b>{fmtBytes(files.budget)}</b> of {files.gpu === "system" ? "system memory" : "GPU memory"} right now, of{" "}
          {fmtBytes(files.total_memory)}.
          {files.format === "gguf" && largestFit && rec && largestFit.name !== rec.name && (
            <>
              {" "}
              The largest that fits is <b>{largestFit.tag}</b>.
            </>
          )}
        </span>
      </div>
      {files.vision && (
        <div className="banner info">
          <Eye size={14} /> Understands images. The vision projector ({fmtBytes(files.projector_size)}) downloads automatically.
        </div>
      )}
      {files.format === "mlx" && !files.mlx_supported && (
        <div className="banner err">This is an MLX model, which runs only on Apple Silicon Macs. Look for a GGUF version under Other versions.</div>
      )}
      {files.format === "mlx" && files.mlx_runs === false && (
        <div className="banner err">
          Your MLX runtime doesn't support the <code>{files.mlx_arch}</code> architecture yet. Update it in Settings → Engine, or pick a GGUF version.
        </div>
      )}
      {files.format === "mlx" && files.mlx_supported && !mlx.installed && (
        <div className="banner warn row gap">
          <span className="grow">MLX models run on mlx-lm. Install the MLX runtime to chat with this one.</span>
          <button className="btn sm" onClick={() => go("settings")}>
            Settings
          </button>
        </div>
      )}
      {files.format === "gguf" && (
        <div className="row gap small">
          <span className="muted grow">
            {files.variants.length} quantisation{files.variants.length === 1 ? "" : "s"}. Fewer bits use less memory and run faster; more bits are more accurate.
          </span>
          <label className="row gap4">
            <input type="checkbox" checked={fitsOnly} onChange={(e) => setFitsOnly(e.target.checked)} /> Only what fits
          </label>
        </div>
      )}
      <div className="variants">
        {list.map((v) => {
          const p = pulls[v.name];
          const installed = v.installed || p?.state === "done";
          const ql = quality(v.bits);
          const ratio = files.budget ? v.memory / files.budget : 0;
          const fit: Fit = !files.budget ? "" : !v.fits ? "bad" : ratio > 0.7 ? "tight" : "good";
          return (
            <div key={v.name} className={`variant ${v.default ? "rec" : ""}`}>
              <div className="grow" style={{ minWidth: 0 }}>
                <div className="row gap wrap">
                  <span className="strong mono">{v.tag}</span>
                  {v.default && files.format === "gguf" && <span className="cap accent">recommended</span>}
                  {installed && <span className="cap ok">installed</span>}
                  {v.files.length > 1 && files.format === "gguf" && <span className="cap">{v.files.length} parts</span>}
                  {ql && (
                    <span className={`muted small q-${ql.level}`}>
                      {v.bits?.toFixed(1)} bits · {ql.label}
                    </span>
                  )}
                </div>
                <div className="row gap small wrap">
                  <span>{fmtBytes(v.size)} download</span>
                  <span className="muted">· needs ~{fmtBytes(v.memory)}</span>
                  {v.plan && <span className="muted">· {fmtCtx(v.plan.ctx)} context{v.plan.cache_type !== "f16" ? ` (${v.plan.cache_type} cache)` : ""}</span>}
                </div>
                {fit && (
                  <div className="mem-meter" title={v.plan?.reason ?? ""}>
                    <div className={fit} style={{ width: `${Math.min(100, ratio * 100)}%` }} />
                    <span className={`fit ${fit}`}>{FIT_LABEL[fit]}</span>
                  </div>
                )}
                {p && isActive(p) && <Progress p={p} />}
                {p?.state === "failed" && <div className="err small">{p.error}</div>}
              </div>
              <div className="stack" style={{ gap: 4, alignItems: "flex-end" }}>
                {installed ? (
                  <button
                    className="btn sm"
                    onClick={() => {
                      newChat(v.name);
                      go("chat");
                    }}
                  >
                    <Check size={14} /> Chat
                  </button>
                ) : p && isActive(p) ? (
                  <button className="btn ghost sm" onClick={() => pausePull(v.name)}>
                    Pause
                  </button>
                ) : (
                  <button
                    className={`btn sm ${v.fits ? "primary" : ""}`}
                    disabled={files.format === "mlx" && !files.mlx_supported}
                    onClick={() => pullModel(v.name)}
                  >
                    <Download size={14} /> {p?.state === "paused" ? "Resume" : p?.state === "failed" ? "Retry" : "Get"}
                  </button>
                )}
                <div className="row gap4">
                  {p && !installed && (
                    <ConfirmButton
                      title="Cancel and delete what's downloaded"
                      icon={<Trash2 size={12} />}
                      question={`Cancel and delete ${fmtBytes(p.completed)}?`}
                      action="Cancel download"
                      skip={p.completed < 50e6}
                      onConfirm={() => cancelPull(v.name)}
                    />
                  )}
                  <button className="icon-btn" title={`Copy “cranium pull ${v.name}”`} onClick={() => copy(v)}>
                    {copied === v.name ? <Check size={12} /> : <Copy size={12} />}
                  </button>
                </div>
              </div>
            </div>
          );
        })}
        {list.length === 0 && <div className="muted pad">None of these fit in memory right now.</div>}
      </div>
      <div className="muted small">
        {files.format === "gguf"
          ? "Context sizes are what Cranium would pick automatically for the memory free right now."
          : "MLX checkpoints come as one download; memory is estimated from the weights."}{" "}
        Downloads run in the background, so you can keep browsing.
      </div>
    </div>
  );
}

function CardTab({ repo, info }: { repo: string; info: HfModel | null }) {
  const html = useMemo(() => (info?.card ? renderCard(info.card, repo) : ""), [info, repo]);
  if (!info) return <div className="muted pad">Loading model card…</div>;
  if (!info.card) return <div className="muted pad">This repository has no model card.</div>;
  return <div className="md hf-card" dangerouslySetInnerHTML={{ __html: html }} />;
}

function DetailsTab({ info, files }: { info: HfModel | null; files: RepoFiles | null }) {
  if (!info && !files) return <div className="muted pad">Loading…</div>;
  const h = files?.header;
  const langs = Array.isArray(info?.languages) ? info!.languages.join(", ") : info?.languages;
  const rows: [string, React.ReactNode][] = [
    ["Format", files?.format === "mlx" || info?.format === "mlx" ? "MLX (safetensors, runs on mlx-lm)" : "GGUF (runs on llama.cpp)"],
    ["Architecture", h?.architecture ?? info?.architecture],
    ["Parameters", fmtParams(info?.params) || info?.size_label || h?.size_label],
    ["Layers", h?.layers],
    ["Experts", h?.experts ? `${h.experts_used ?? "?"} active of ${h.experts}` : null],
    ["Max context", (h?.context_length ?? info?.context_length) ? `${fmtCtx(h?.context_length ?? info?.context_length)} tokens` : null],
    ["KV cache", h?.kv ? `${fmtBytes(h.kv * 1024)} per 1k tokens (f16)` : null],
    ["Task", info?.task],
    ["License", info?.license ?? h?.license],
    [
      "Base model",
      info?.base_model ? (
        <a href={`https://huggingface.co/${info.base_model}`} target="_blank" rel="noreferrer">
          {info.base_model}
        </a>
      ) : null,
    ],
    ["Languages", langs],
    ["Chat template", info?.chat_template ? "Included in the file" : null],
    ["Created", info?.created_at ? new Date(info.created_at).toLocaleDateString() : null],
    ["Updated", info?.last_modified ? new Date(info.last_modified).toLocaleString() : null],
  ];
  return (
    <dl className="kv-grid">
      {rows
        .filter(([, v]) => v !== null && v !== undefined && v !== "")
        .map(([k, v]) => (
          <div key={k} className="contents">
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
    </dl>
  );
}

function VersionsTab({ repo, info, mlx, onOpen }: { repo: string; info: HfModel | null; mlx: boolean; onOpen: (r: string) => void }) {
  const [lists, setLists] = useState<{ gguf: HfModel[]; mlx: HfModel[] } | null>(null);
  const base = info?.base_model;
  useEffect(() => {
    if (!base) return;
    Promise.all([
      api.explore({ base, format: "gguf", sort: "downloads", limit: 15 }).then((r) => r.results),
      mlx ? api.explore({ base, format: "mlx", sort: "downloads", limit: 15 }).then((r) => r.results) : Promise.resolve([]),
    ])
      .then(([g, m]) => setLists({ gguf: g, mlx: m }))
      .catch(() => setLists({ gguf: [], mlx: [] }));
  }, [base, mlx]);
  if (!info) return <div className="muted pad">Loading…</div>;
  if (!base) return <div className="muted pad">This repository doesn't name a base model, so there's nothing to compare against.</div>;
  if (!lists) return <div className="muted pad">Finding other versions of {base}…</div>;
  const section = (title: string, items: HfModel[]) =>
    items.length > 0 && (
      <>
        <h4 className="sub">{title}</h4>
        <div className="list">
          {items.map((m) => (
            <button key={m.id} className={`list-row ${m.id === repo ? "on" : ""}`} onClick={() => onOpen(m.id)}>
              <div className="grow" style={{ minWidth: 0 }}>
                <div className="strong small ellipsis">{m.id.split("/")[1]}</div>
                <div className="muted small">
                  {m.author} · updated {fmtAgo(m.last_modified)}
                </div>
              </div>
              <span className="muted small row gap4">
                <Download size={11} /> {fmtCount(m.downloads)}
              </span>
            </button>
          ))}
        </div>
      </>
    );
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="muted small">
        Other quantisations of <b>{base}</b>, most downloaded first. Publishers differ in the quants they offer and how they make them.
      </div>
      {section("GGUF", lists.gguf)}
      {section("MLX", lists.mlx)}
      {!lists.gguf.length && !lists.mlx.length && <div className="muted pad">No other versions found.</div>}
    </div>
  );
}

function Progress({ p }: { p: Pull }) {
  const pct = p.total ? (p.completed / p.total) * 100 : 0;
  const eta = p.bytes_per_sec > 0 ? (p.total - p.completed) / p.bytes_per_sec : 0;
  return (
    <div className="progress-wrap">
      <div className="progress">
        <div style={{ width: `${pct}%` }} />
      </div>
      <div className="muted small row between">
        <span>
          {p.state === "retrying"
            ? `Connection lost, retrying${p.retry_in ? ` in ${p.retry_in}s` : ""}`
            : p.state === "queued"
              ? "Queued"
              : p.total
                ? `${fmtBytes(p.completed)} / ${fmtBytes(p.total)}`
                : p.status}
        </span>
        {p.bytes_per_sec > 0 && p.state === "downloading" && (
          <span>
            {fmtBytes(p.bytes_per_sec)}/s · {eta < 60 ? `${Math.ceil(eta)}s` : `${Math.ceil(eta / 60)}m`} left
          </span>
        )}
      </div>
    </div>
  );
}

function DownloadsTray({ go }: { go: (v: View) => void }) {
  const active = Object.values(useStore((s) => s.pulls)).filter(isActive);
  if (!active.length) return null;
  const done = active.reduce((a, p) => a + p.completed, 0);
  const total = active.reduce((a, p) => a + p.total, 0);
  return (
    <button className="dl-strip" onClick={() => go("downloads")}>
      <Download size={14} className="accent-text" />
      <span className="grow">
        Downloading {active.length === 1 ? active[0].name : `${active.length} models`}
        {total ? ` · ${Math.floor((done / total) * 100)}%` : ""}
      </span>
      <span className="muted small">View downloads →</span>
    </button>
  );
}
