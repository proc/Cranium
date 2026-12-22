// Client for the Cranium engine HTTP API (Ollama-compatible + extras).

import { invoke } from "@tauri-apps/api/core";

export const inTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
/** Served by the engine to a browser (remote access), behind a password sign-in. */
export const inWeb = !inTauri && !import.meta.env.DEV;

export type EngineInfo = { url: string; embedded: boolean; error: string | null; version: string };

let base = "http://127.0.0.1:11435";
let engine: EngineInfo | null = null;

export async function initEngine(): Promise<EngineInfo> {
  if (inTauri) {
    engine = await invoke<EngineInfo>("engine_info");
  } else if (inWeb) {
    const s = await auth.session();
    engine = { url: location.origin, embedded: false, error: null, version: s.version };
  } else {
    // Browser (dev) mode: `?engine=http://127.0.0.1:PORT` points at another engine.
    const override = new URLSearchParams(location.search).get("engine");
    if (override && /^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(override)) base = override;
    engine = { url: base, embedded: false, error: null, version: "dev" };
  }
  base = engine.url;
  return engine;
}

export const engineInfo = () => engine;

export type Session = { configured: boolean; authenticated: boolean; version: string };

/** Web sign-in (only meaningful in the browser). */
export const auth = {
  session: async (): Promise<Session> => (await fetch("/auth/session")).json(),
  login: async (password: string) => {
    const r = await fetch("/auth/login", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ password }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error ?? `${r.status} ${r.statusText}`);
  },
  logout: async () => {
    await fetch("/auth/logout", { method: "POST" });
    location.reload();
  },
};

/** The browser's session ended (expired, or the password changed): show the sign-in page. */
function checkSignedOut(r: Response) {
  if (inWeb && r.status === 401) window.dispatchEvent(new Event("cranium:signed-out"));
}

export type Details = {
  family: string;
  parameter_size: string;
  quantization_level: string;
  format: string;
};

export type Model = {
  name: string;
  size: number;
  digest: string;
  modified_at: string;
  details: Details;
  cranium?: {
    /** huggingface | local | ollama | lmstudio | server:<id> */
    source: string;
    server_name?: string;
    remote_id?: string;
    embedding?: boolean;
    speech?: boolean;
    vision?: boolean;
    tools?: boolean;
    context_length?: number | null;
    /** A server model Cranium can load/unload (oMLX, Ollama). */
    manages_memory?: boolean;
  };
};

export type ServerCfg = {
  id: string;
  name: string;
  url: string;
  api_key?: string | null;
  start_command?: string[];
  enabled: boolean;
  kind: string;
  detected?: boolean;
};

export type ServerStatus = ServerCfg & { online: boolean; models: number; error: string | null; can_start: boolean };
export type ImportSource = { id: string; name: string; path: string | null; enabled: boolean; found: number; skipped: number };

export type ShowInfo = {
  capabilities: string[];
  template: string;
  system: string;
  parameters: string;
  license: string;
  model_info: Record<string, unknown>;
  details: Details;
  cranium: {
    name: string;
    source: string;
    files: string[];
    mmproj: string | null;
    size: number;
    context_length: number | null;
    params: ModelParams;
    /** What the model came with (e.g. imported Ollama parameters). */
    defaults?: ModelParams;
    plan?: Plan | null;
    memory_budget?: number;
  };
};

export type Running = {
  /** GPU memory filled up after it loaded; it may spill into system RAM until reloaded. */
  vram_full?: boolean;
  name: string;
  state?: "loading" | "ready";
  engine?: string;
  weights_bytes?: number;
  kv_bytes?: number;
  cache_type?: string | null;
  ctx_auto?: boolean;
  ctx_reason?: string | null;
  speculative?: string | null;
  size: number;
  context_length: number;
  parallel: number;
  embedding: boolean;
  pid: number | null;
  port: number;
  active_requests: number;
  uptime_secs: number;
  expires_in_secs: number | null;
  /** Set for models a connected server (oMLX, Ollama) has loaded; engine is "server". */
  server_name?: string;
};

export type PublicCfg = {
  enabled: boolean;
  mode: "tailscale" | "cloudflare" | "dyndns" | "listener";
  port: number;
  bind: string;
  tailscale_https_port: number;
  cloudflare_tunnel_token: string | null;
  cloudflare_hostname: string | null;
  dyndns_provider: string;
  dyndns_hostname: string;
  dyndns_token: string | null;
  upnp: boolean;
  acme_email: string | null;
  rate_limit_per_min: number;
  max_concurrent_per_key: number;
  keys: { id: string; name: string; prefix: string; created_at: string }[];
};
export type PublicInfo = {
  status: { state: string; mode: string; url: string | null; detail: string | null; action_url: string | null; public_ip: string | null; notes: string[] };
  port: number;
  keys: { id: string; name: string; prefix: string; created_at: string }[];
  tailscale: boolean;
  cloudflared: boolean;
  web_password_set: boolean;
};

export type LoadSettings = {
  cache_type_k?: string;
  cache_type_v?: string;
  flash_attn?: string;
  gpu_layers?: number;
  n_cpu_moe?: number;
  load_mode?: string;
  swa_full?: boolean;
  cache_prompt?: boolean;
  cache_reuse?: number;
  speculative?: string;
  spec_draft_max?: number;
  batch_size?: number;
  ubatch_size?: number;
  threads?: number;
  threads_batch?: number;
  parallel?: number;
  keep_alive_secs?: number;
  rope_scaling?: string;
  rope_freq_base?: number;
  rope_freq_scale?: number;
  yarn_orig_ctx?: number;
  mlx_kv_bits?: number;
  mlx_prefill_step?: number;
  mlx_max_tokens?: number;
};
export type ModelParams = {
  num_ctx?: number;
  system?: string;
  /** Thinking for requests that don't choose; unset = the model's default. */
  thinking?: boolean;
  options: Record<string, unknown>;
  extra_args?: string[];
  load: LoadSettings;
};
export type Plan = { ctx: number; cache_type: string; cache_auto: boolean; kv_bytes: number; weights_bytes: number; auto: boolean; model_max: number; reason: string };
export type PlanPreview = { plan: Plan | null; memory_budget: number; problem: string | null };

export type LlamaInstalled = { id: string; build: string; backend: string; repo?: string; asset: string; version: string; installed_at: string };
export type LlamaStatus = {
  active: { source: "managed" | "system" | "custom" | "none"; path: string | null; version: string | null };
  current: LlamaInstalled | null;
  installed: LlamaInstalled[];
  system: { path: string; version: string | null } | null;
  settings: { source: string; repo: string; channel: string; backend: string; auto_update: boolean };
  repos: { id: string; github: string }[];
  backends: string[];
  auto_backend: string;
  update: { available?: boolean; repo?: string; build?: string; release?: string | null; channel?: string; size?: number; checked_at?: string; error?: string } | null;
};

export type Counters = {
  requests: number;
  ok: number;
  errors: number;
  cancelled: number;
  prompt_tokens: number;
  gen_tokens: number;
  gen_ms: number;
};
export type StatsSnapshot = {
  uptime_secs: number;
  inflight: {
    id: number;
    model: string;
    client?: string;
    endpoint: string;
    phase: "loading" | "queued" | "processing" | "generating";
    progress_pct?: number;
    prompt_tokens?: number;
    elapsed_ms: number;
    gen_tokens: number;
    tok_per_sec: number | null;
  }[];
  totals: Counters & { tok_per_sec: number | null; avg_ttft_ms: number | null; p50_latency_ms: number | null; p95_latency_ms: number | null; requests_per_min: number };
  models: (Counters & { name: string; tok_per_sec: number | null; avg_ttft_ms: number | null; inflight: number })[];
  endpoints: (Counters & { name: string; tok_per_sec: number | null; avg_ttft_ms: number | null; inflight: number })[];
  timeline: { t: number; requests: number; errors: number; prompt_tokens: number; gen_tokens: number; gen_ms: number }[];
  bucket_secs: number;
  recent: { id: number; model: string; client?: string; endpoint: string; status: "ok" | "error" | "cancelled"; started_at: string; duration_ms: number; ttft_ms: number | null; prompt_tokens: number; gen_tokens: number; tok_per_sec: number | null; error?: string }[];
};

/** A request's prompt (as sent to the model) and the reply so far. */
export type RequestContents = {
  id: number;
  model: string;
  endpoint: string;
  live: boolean;
  request: unknown;
  content: string;
  reasoning: string;
  tool_calls: unknown[];
  truncated: boolean;
};

/** The paged KV cache MLX models keep on disk. */
export type KvCacheInfo = {
  supported: boolean;
  enabled: boolean;
  dir: string;
  limit_bytes: number;
  automatic: boolean;
  bytes: number;
  pages: number;
  models: { model: string; bytes: number; pages: number }[];
  /** Prompt caches loaded mlx-lm models keep in RAM. */
  ram_bytes: number;
  ram_sequences: number;
  ram: { model: string; bytes: number; sequences: number }[];
};

export type MemoryInfo = {
  /** unified: Apple Silicon GPU; vram: discrete GPUs; system: no GPU (CPU only). */
  kind: "unified" | "vram" | "system";
  total: number;
  budget: number;
  free: number;
  used: number;
  system: number;
  devices: { id: string; name: string; total: number; free: number }[];
};

/** "GPU memory" / "VRAM" / "System memory", with the device name. */
export function memoryLabel(m: MemoryInfo | undefined | null): string {
  if (!m) return "Memory";
  if (m.kind === "system") return "System memory (no GPU found)";
  const names = [...new Set(m.devices.map((d) => d.name))];
  const what = m.kind === "unified" ? "GPU memory" : "VRAM";
  return `${what} · ${m.devices.length > 1 ? `${m.devices.length}× ` : ""}${names.join(", ")}`;
}

export type SearchHit = { id: string; downloads: number; likes: number };
export type HfModel = {
  id: string;
  author: string;
  format: "gguf" | "mlx";
  downloads: number;
  likes: number;
  trending: number;
  task: string;
  flags: string[];
  gated: boolean;
  last_modified: string | null;
  created_at: string | null;
  params: number | null;
  size_label: string | null;
  architecture: string | null;
  context_length: number | null;
  license: string | null;
  base_model: string | null;
  languages: string[] | string | null;
  library: string | null;
  card?: string;
  chat_template?: boolean;
};
export type ExploreQuery = { q?: string; format?: string; sort?: string; task?: string; author?: string; base?: string; cursor?: string; limit?: number };
export type Variant = {
  name: string;
  tag: string;
  size: number;
  files: string[];
  installed: boolean;
  default: boolean;
  bits: number | null;
  memory: number;
  fits: boolean;
  plan: { ctx: number; cache_type: string; kv_bytes: number; reason: string } | null;
};
export type RepoFiles = {
  repo: string;
  format: "gguf" | "mlx";
  variants: Variant[];
  vision: boolean;
  projector_size: number;
  budget: number;
  total_memory: number;
  gpu?: "unified" | "vram" | "system";
  mlx_supported: boolean;
  mlx_arch?: string | null;
  /** Whether the installed mlx-lm implements this architecture (null: unknown). */
  mlx_runs?: boolean | null;
  header: {
    architecture: string;
    context_length: number | null;
    layers: number | null;
    experts: number | null;
    experts_used: number | null;
    name: string | null;
    size_label: string | null;
    license: string | null;
    kv: number | null;
  } | null;
};

export type Config = {
  host: string;
  llama_server: string | null;
  keep_alive_secs: number;
  max_loaded_models: number;
  default_ctx: number;
  max_auto_ctx: number;
  gpu_layers: number;
  parallel: number;
  flash_attn: string;
  speculative?: string;
  extra_args: string[];
  cache_prompt?: boolean;
  /** Smallest cached chunk llama.cpp reuses by shifting; 0 = off. */
  cache_reuse?: number;
  kv_ssd_cache?: boolean;
  /** GiB; 0 = automatic. */
  kv_ssd_cache_gb?: number;
  /** Pass --trust-remote-code to MLX models that ship their own code. */
  trust_remote_code?: boolean;
  hf_token: string | null;
  llama_server_resolved?: string | null;
  home?: string;
  models_dir?: string;
  system_memory?: number;
  memory?: MemoryInfo;
  install_hint?: string;
  mlx?: { supported: boolean; server: string | null; version: string | null; vlm_version?: string | null };
  import_ollama: boolean;
  import_lmstudio: boolean;
  import_omlx: boolean;
  autodetect_servers: boolean;
  servers: ServerCfg[];
  public: PublicCfg;
};

async function req<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(base + path, {
    method,
    headers: body ? { "content-type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  if (!r.ok) {
    checkSignedOut(r);
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j.error) msg = typeof j.error === "string" ? j.error : (j.error.message ?? msg);
    } catch {}
    throw new Error(msg);
  }
  const text = await r.text();
  return (text ? JSON.parse(text) : {}) as T;
}

/** Iterate NDJSON objects from a streaming response. */
async function* ndjson(r: Response): AsyncGenerator<any> {
  const reader = r.body!.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line) continue;
      const v = JSON.parse(line);
      if (v.error) throw new Error(v.error);
      yield v;
    }
  }
  if (buf.trim()) {
    const v = JSON.parse(buf);
    if (v.error) throw new Error(v.error);
    yield v;
  }
}

async function stream(path: string, body: unknown, signal?: AbortSignal) {
  const r = await fetch(base + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok) {
    checkSignedOut(r);
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j.error) msg = j.error;
    } catch {}
    throw new Error(msg);
  }
  return ndjson(r);
}

export const api = {
  version: () => req<{ version: string }>("GET", "/api/version"),
  tags: () => req<{ models: Model[] }>("GET", "/api/tags").then((r) => r.models),
  ps: () => req<{ models: Running[] }>("GET", "/api/ps").then((r) => r.models),
  show: (model: string) => req<ShowInfo>("POST", "/api/show", { model }),
  remove: (model: string) => req("DELETE", "/api/delete", { model }),
  copy: (source: string, destination: string) => req("POST", "/api/copy", { source, destination }),
  create: (body: Record<string, unknown>) => req("POST", "/api/create", body),
  unload: (model: string) => req<{ unloaded: boolean }>("POST", "/api/unload", { model }),
  load: (model: string) => req("POST", "/api/chat", { model, messages: [] }),
  logs: (model: string, lines = 200) =>
    req<{ lines: string[] }>("GET", `/api/logs?model=${encodeURIComponent(model)}&lines=${lines}`).then((r) => r.lines),
  search: (q: string, limit = 30) =>
    req<{ results: SearchHit[] }>("GET", `/api/search?q=${encodeURIComponent(q)}&limit=${limit}`).then((r) => r.results),
  variants: (repo: string) => req<RepoFiles>("GET", `/api/variants?repo=${encodeURIComponent(repo)}`),
  explore: (q: ExploreQuery) => {
    const p = new URLSearchParams();
    for (const [k, v] of Object.entries(q)) if (v !== undefined && v !== "") p.set(k, String(v));
    return req<{ results: HfModel[]; next: string | null }>("GET", `/api/hf/explore?${p}`);
  },
  hfModel: (repo: string) => req<HfModel>("GET", `/api/hf/model?repo=${encodeURIComponent(repo)}`),
  config: () => req<Config>("GET", "/api/config"),
  memory: () => req<MemoryInfo>("GET", "/api/memory"),
  kvCache: () => req<KvCacheInfo>("GET", "/api/kv-cache"),
  clearKvCache: () => req<{ ram_bytes: number; not_cleared: string[] }>("DELETE", "/api/kv-cache"),
  saveConfig: (c: Config) => req<{ restart_required: boolean }>("PUT", "/api/config", c),
  sources: () => req<{ imports: ImportSource[]; servers: ServerStatus[] }>("GET", "/api/sources"),
  syncSources: () => req("POST", "/api/sources/sync"),
  startServer: (id: string) => req("POST", "/api/servers/start", { id }),
  installMlx: () => stream("/api/runtime/mlx", {}),
  llamaStatus: () => req<LlamaStatus>("GET", "/api/runtime/llama"),
  llamaCheck: () => req("POST", "/api/runtime/llama/check"),
  llamaInstall: (build?: string) => stream("/api/runtime/llama/install", build ? { build } : {}),
  llamaActivate: (id: string) => req("POST", "/api/runtime/llama/activate", { id }),
  llamaRemove: (id: string) => req("DELETE", `/api/runtime/llama/${id}`),
  stats: () => req<StatsSnapshot>("GET", "/api/stats?recent=40"),
  resetStats: () => req("POST", "/api/stats/reset"),
  requestContents: (id: number) => req<RequestContents>("GET", `/api/stats/requests/${id}`),
  saveModelSettings: (model: string, p: ModelParams) =>
    req<{ params: ModelParams; plan: Plan | null; loaded: boolean }>("POST", "/api/models/settings", { model, ...p }),
  previewPlan: (model: string, num_ctx: number | null, load: LoadSettings) =>
    req<PlanPreview>("POST", "/api/models/plan", { model, num_ctx, load }),
  publicInfo: () => req<PublicInfo>("GET", "/api/public"),
  setWebPassword: (password: string | null) => req<{ web_password_set: boolean }>("POST", "/api/public/password", { password }),
  loadChats: () => req<unknown[]>("GET", "/api/chats"),
  saveChats: (data: string) =>
    fetch(base + "/api/chats", { method: "PUT", headers: { "content-type": "application/json" }, body: data }).then((r) => {
      checkSignedOut(r);
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    }),
  createKey: (name: string) => req<{ id: string; name: string; prefix: string; key: string }>("POST", "/api/public/keys", { name }),
  deleteKey: (id: string) => req("DELETE", `/api/public/keys/${id}`),
  pull: (model: string, signal?: AbortSignal) => stream("/api/pull", { model }, signal),
  downloads: () => req<{ downloads: import("./store").Pull[] }>("GET", "/api/downloads").then((r) => r.downloads),
  downloadAdd: (model: string) => req("POST", "/api/downloads", { model }),
  downloadPause: (model: string) => req("POST", "/api/downloads/pause", { model }),
  downloadRemove: (model: string) => req("POST", "/api/downloads/remove", { model }),
  downloadsClear: () => req("POST", "/api/downloads/clear"),
  chat: (body: unknown, signal?: AbortSignal) => stream("/api/chat", body, signal),
};

/** Benchmarks: dataset pages (cached by the engine), saved runs, the Python runner. */
export const benchApi = {
  /** {config: {split: number of files}} */
  splits: (dataset: string) => req<Record<string, Record<string, number>>>("GET", `/api/bench/hf/splits?dataset=${encodeURIComponent(dataset)}`),
  /** Every row of a split (only `columns`, when given). Downloaded once, then cached by the engine. */
  table: (dataset: string, config: string, split: string, columns?: string[]) =>
    req<any[]>("GET", `/api/bench/hf/table?${new URLSearchParams({ dataset, config, split, columns: (columns ?? []).join(",") })}`),
  python: (code: string, timeout_ms: number) =>
    req<{ ok: boolean; timed_out: boolean; code?: number; stdout: string; stderr: string; ms: number }>("POST", "/api/bench/python", { code, timeout_ms }),
  runs: () => req<unknown[]>("GET", "/api/bench/runs"),
  saveRun: (id: string, run: unknown) => req("PUT", `/api/bench/runs/${id}`, run),
  deleteRun: (id: string) => req("DELETE", `/api/bench/runs/${id}`),
};

/** Open a web link in the user's browser. */
export async function openUrl(url: string) {
  if (inTauri) await invoke("open_url", { url });
  else window.open(url, "_blank", "noopener");
}

export function fmtAgo(iso: string | null | undefined): string {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  if (s < 86400 * 30) return `${Math.round(s / 86400)}d ago`;
  if (s < 86400 * 365) return `${Math.round(s / 86400 / 30)}mo ago`;
  return `${(s / 86400 / 365).toFixed(1)}y ago`;
}

export function fmtParams(n: number | null | undefined): string {
  if (!n) return "";
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e11 ? 0 : 1).replace(/\.0$/, "")}B`;
  return `${Math.round(n / 1e6)}M`;
}

export function fmtCtx(n: number | null | undefined): string {
  if (!n) return "";
  return n >= 1024 ? `${Math.round(n / 1024)}k` : String(n);
}

export async function reveal(path: string) {
  if (inTauri) await invoke("reveal", { path });
}

// ---------- formatting ----------

export function fmtBytes(b: number): string {
  if (!b) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  // Binary units, as Windows, macOS Activity Monitor and GPU tools report
  // memory: a 24 GB card is 24 × 1024³ bytes.
  while (b >= 1024 && i < u.length - 1) {
    b /= 1024;
    i++;
  }
  return `${b.toFixed(i === 0 ? 0 : b < 10 ? 2 : 1)} ${u[i]}`;
}

export function fmtCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

export function fmtDuration(s: number): string {
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

export function shortName(name: string): string {
  // Ollama-style names keep their tag ("qwen3-coder:30b"); HF tags are quant labels.
  if (name.startsWith("ollama/")) return name.slice("ollama/".length).split("/").pop()!;
  const repo = name.startsWith("@") ? name : name.split(":")[0];
  const base = repo.split("/").pop() ?? repo;
  return base.replace(/-GGUF$/i, "");
}

/** Human label + grouping key for where a model comes from. */
export function sourceOf(m: Pick<Model, "name" | "cranium">): { key: string; label: string; remote: boolean } {
  const src = m.cranium?.source ?? "local";
  if (src.startsWith("server:")) return { key: src, label: m.cranium?.server_name ?? src.slice(7), remote: true };
  if (src === "ollama") return { key: src, label: "Ollama", remote: false };
  if (src === "lmstudio") return { key: src, label: "LM Studio", remote: false };
  if (src === "omlx") return { key: src, label: "oMLX", remote: false };
  if (src === "huggingface") return { key: src, label: "Hugging Face", remote: false };
  return { key: "local", label: "Local", remote: false };
}

export function tagOf(name: string): string | null {
  if (name.startsWith("@") || name.startsWith("ollama/")) return null;
  const i = name.lastIndexOf(":");
  return i >= 0 ? name.slice(i + 1) : null;
}
