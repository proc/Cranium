// App state: chats (persisted), in-flight generations, downloads, model list.
// A tiny observable store consumed with useSyncExternalStore.

import { useSyncExternalStore } from "react";
import { invoke } from "@tauri-apps/api/core";
import { api, inTauri, Model } from "./api";

export type Stats = {
  promptTokens: number;
  promptMs: number;
  genTokens: number;
  genMs: number;
  loadMs: number;
  totalMs: number;
};

export type Msg = {
  id: string;
  role: "user" | "assistant";
  content: string;
  thinking?: string;
  thinkingMs?: number;
  images?: string[];
  toolCalls?: { function: { name: string; arguments: unknown } }[];
  stats?: Stats;
  error?: string;
  model?: string;
};

export type ChatOptions = {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  num_ctx?: number;
  num_predict?: number;
  seed?: number;
};

export type Chat = {
  id: string;
  title: string;
  model: string;
  system: string;
  options: ChatOptions;
  think: boolean | null;
  messages: Msg[];
  created: number;
  updated: number;
};

export type Phase = "loading" | "processing" | "thinking" | "writing";
/** A reply being generated: what the model is doing right now. */
export type Gen = {
  controller: AbortController;
  msgId: string;
  phase: Phase;
  /** Prompt processing progress (tokens), when the engine reports it. */
  progress?: { processed: number; total: number };
  since: number;
};

/** A download, as the engine reports it (downloads run in the engine). */
export type Pull = {
  name: string;
  state: "queued" | "downloading" | "retrying" | "paused" | "failed" | "done";
  status: string;
  total: number;
  completed: number;
  bytes_per_sec: number;
  error: string | null;
  attempts: number;
  retry_in: number | null;
  added_at: string;
  finished_at: string | null;
};
export const isActive = (p: Pull) => p.state === "queued" || p.state === "downloading" || p.state === "retrying";

type State = {
  chats: Chat[];
  activeChat: string | null;
  generating: Record<string, Gen>;
  pulls: Record<string, Pull>;
  models: Model[];
  modelsLoaded: boolean;
  defaultModel: string | null;
};

let state: State = {
  chats: [],
  activeChat: null,
  generating: {},
  pulls: {},
  models: [],
  modelsLoaded: false,
  defaultModel: localGet("cranium.defaultModel"),
};

const listeners = new Set<() => void>();

function set(patch: Partial<State> | ((s: State) => Partial<State>)) {
  const p = typeof patch === "function" ? patch(state) : patch;
  state = { ...state, ...p };
  listeners.forEach((l) => l());
}

export function useStore<T>(sel: (s: State) => T): T {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => sel(state),
  );
}

export const getState = () => state;

function localGet(k: string): string | null {
  try {
    return localStorage.getItem(k);
  } catch {
    return null;
  }
}
function localSet(k: string, v: string) {
  try {
    localStorage.setItem(k, v);
  } catch {}
}

export const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

// ---------- persistence ----------

let saveTimer: number | undefined;
function persist() {
  clearTimeout(saveTimer);
  saveTimer = window.setTimeout(async () => {
    const data = JSON.stringify(state.chats);
    try {
      if (inTauri) await invoke("save_chats", { data });
      else await api.saveChats(data);
    } catch (e) {
      console.error("saving chats failed", e);
    }
  }, 400);
}

export async function loadChats() {
  let raw = "[]";
  try {
    raw = inTauri ? await invoke<string>("load_chats") : JSON.stringify(await api.loadChats());
  } catch (e) {
    console.error(e);
  }
  let chats: Chat[] = [];
  try {
    chats = JSON.parse(raw);
  } catch {}
  chats.sort((a, b) => b.updated - a.updated);
  set({ chats, activeChat: chats[0]?.id ?? null });
}

// ---------- models ----------

export async function refreshModels() {
  try {
    const models = await api.tags();
    set({ models, modelsLoaded: true });
  } catch (e) {
    set({ modelsLoaded: true });
    throw e;
  }
}

export function setDefaultModel(name: string) {
  localSet("cranium.defaultModel", name);
  set({ defaultModel: name });
}

// ---------- chats ----------

function updateChat(id: string, f: (c: Chat) => Chat) {
  set((s) => ({ chats: s.chats.map((c) => (c.id === id ? f(c) : c)) }));
  persist();
}

function updateMsg(chatId: string, msgId: string, f: (m: Msg) => Msg) {
  updateChat(chatId, (c) => ({ ...c, messages: c.messages.map((m) => (m.id === msgId ? f(m) : m)) }));
}

export function newChat(model?: string): string {
  const chatModels = state.models.filter((m) => !isEmbedding(m));
  const pick =
    model ??
    (state.defaultModel && chatModels.some((m) => m.name === state.defaultModel) ? state.defaultModel : null) ??
    chatModels[0]?.name ??
    "";
  // Reuse an empty chat instead of piling them up.
  const empty = state.chats.find((c) => c.messages.length === 0);
  if (empty) {
    updateChat(empty.id, (c) => ({ ...c, model: model ?? c.model ?? pick }));
    set({ activeChat: empty.id });
    return empty.id;
  }
  const chat: Chat = {
    id: uid(),
    title: "New chat",
    model: pick,
    system: "",
    options: {},
    think: null,
    messages: [],
    created: Date.now(),
    updated: Date.now(),
  };
  set((s) => ({ chats: [chat, ...s.chats], activeChat: chat.id }));
  persist();
  return chat.id;
}

export function selectChat(id: string) {
  set({ activeChat: id });
}

export function deleteChat(id: string) {
  stopGenerating(id);
  set((s) => {
    const chats = s.chats.filter((c) => c.id !== id);
    return { chats, activeChat: s.activeChat === id ? (chats[0]?.id ?? null) : s.activeChat };
  });
  persist();
}

export function renameChat(id: string, title: string) {
  updateChat(id, (c) => ({ ...c, title }));
}

export function setChatModel(id: string, model: string) {
  updateChat(id, (c) => ({ ...c, model }));
  setDefaultModel(model);
}

export function setChatSettings(id: string, patch: Partial<Pick<Chat, "system" | "options" | "think">>) {
  updateChat(id, (c) => ({ ...c, ...patch }));
}

/** Models you can't chat with (embeddings, rerankers, text-to-speech). */
export function isEmbedding(m: Model) {
  if (m.cranium?.embedding || m.cranium?.speech) return true;
  const f = m.details.family?.toLowerCase() ?? "";
  return f.includes("bert") || f === "t5encoder" || /embed/i.test(m.name);
}

export function stopGenerating(chatId: string) {
  state.generating[chatId]?.controller.abort();
}

export async function send(chatId: string, text: string, images: string[] = []) {
  const chat = state.chats.find((c) => c.id === chatId);
  if (!chat || state.generating[chatId]) return;
  const user: Msg = { id: uid(), role: "user", content: text, images: images.length ? images : undefined };
  updateChat(chatId, (c) => ({
    ...c,
    messages: [...c.messages, user],
    title: c.messages.length === 0 ? titleFrom(text) : c.title,
    updated: Date.now(),
  }));
  await generate(chatId);
}

/** Drop the last assistant reply and generate it again. */
export async function regenerate(chatId: string) {
  const chat = state.chats.find((c) => c.id === chatId);
  if (!chat || state.generating[chatId]) return;
  const msgs = [...chat.messages];
  while (msgs.length && msgs[msgs.length - 1].role === "assistant") msgs.pop();
  updateChat(chatId, (c) => ({ ...c, messages: msgs }));
  await generate(chatId);
}

/** Edit a user message and regenerate from there. */
export async function editAndResend(chatId: string, msgId: string, text: string) {
  const chat = state.chats.find((c) => c.id === chatId);
  if (!chat || state.generating[chatId]) return;
  const i = chat.messages.findIndex((m) => m.id === msgId);
  if (i < 0) return;
  const msgs = chat.messages.slice(0, i + 1).map((m) => (m.id === msgId ? { ...m, content: text } : m));
  updateChat(chatId, (c) => ({ ...c, messages: msgs }));
  await generate(chatId);
}

function titleFrom(text: string) {
  const t = text.replace(/\s+/g, " ").trim();
  return t.length > 48 ? t.slice(0, 46) + "…" : t || "New chat";
}

async function generate(chatId: string) {
  const chat = state.chats.find((c) => c.id === chatId)!;
  if (!chat.model) {
    const msgId = uid();
    updateChat(chatId, (c) => ({
      ...c,
      messages: [...c.messages, { id: msgId, role: "assistant", content: "", error: "Pick a model first (top of the chat)." }],
    }));
    return;
  }
  const history = chat.messages;
  const reply: Msg = { id: uid(), role: "assistant", content: "", model: chat.model };
  updateChat(chatId, (c) => ({ ...c, messages: [...c.messages, reply] }));
  const controller = new AbortController();
  set((s) => ({ generating: { ...s.generating, [chatId]: { controller, msgId: reply.id, phase: "loading", since: Date.now() } } }));

  const messages: any[] = [];
  if (chat.system.trim()) messages.push({ role: "system", content: chat.system });
  for (const m of history) {
    if (m.error) continue;
    const o: any = { role: m.role, content: m.content };
    if (m.images?.length) o.images = m.images;
    messages.push(o);
  }
  const options: Record<string, number> = {};
  for (const [k, v] of Object.entries(chat.options)) if (v !== undefined && v !== null && !Number.isNaN(v)) options[k] = v;
  const body: any = { model: chat.model, messages, stream: true, options, cranium_progress: true };
  if (chat.think !== null) body.think = chat.think;

  let content = "";
  let thinking = "";
  let thinkStart = 0;
  let thinkingMs: number | undefined;
  let frame = 0;
  const flush = () => {
    frame = 0;
    updateMsg(chatId, reply.id, (m) => ({ ...m, content, thinking: thinking || undefined, thinkingMs }));
  };
  const setPhase = (phase: Phase, progress?: Gen["progress"]) => {
    const g = state.generating[chatId];
    if (g && (g.phase !== phase || progress)) set((s) => ({ generating: { ...s.generating, [chatId]: { ...g, phase, progress: progress ?? g.progress } } }));
  };

  try {
    // The engine answers once the model is loaded; from then on it's reading the prompt.
    const events = await api.chat(body, controller.signal);
    setPhase("processing");
    for await (const ev of events) {
      if (ev.cranium_progress) {
        setPhase("processing", { processed: ev.cranium_progress.processed, total: ev.cranium_progress.total });
        continue;
      }
      const m = ev.message ?? {};
      if (m.thinking) {
        if (!thinkStart) thinkStart = performance.now();
        thinking += m.thinking;
        setPhase("thinking");
      }
      if (m.content) {
        if (thinkStart && thinkingMs === undefined) thinkingMs = performance.now() - thinkStart;
        content += m.content;
        setPhase("writing");
      }
      if (m.tool_calls?.length) {
        updateMsg(chatId, reply.id, (x) => ({ ...x, toolCalls: m.tool_calls }));
      }
      if (ev.done) {
        if (thinkStart && thinkingMs === undefined) thinkingMs = performance.now() - thinkStart;
        const stats: Stats = {
          promptTokens: ev.prompt_eval_count ?? 0,
          promptMs: (ev.prompt_eval_duration ?? 0) / 1e6,
          genTokens: ev.eval_count ?? 0,
          genMs: (ev.eval_duration ?? 0) / 1e6,
          loadMs: (ev.load_duration ?? 0) / 1e6,
          totalMs: (ev.total_duration ?? 0) / 1e6,
        };
        updateMsg(chatId, reply.id, (x) => ({ ...x, stats }));
      }
      if (!frame) frame = requestAnimationFrame(flush);
    }
  } catch (e: any) {
    if (e?.name !== "AbortError") {
      updateMsg(chatId, reply.id, (x) => ({ ...x, error: String(e?.message ?? e) }));
    }
  } finally {
    if (frame) cancelAnimationFrame(frame);
    flush();
    set((s) => {
      const g = { ...s.generating };
      delete g[chatId];
      return { generating: g };
    });
    updateChat(chatId, (c) => ({ ...c, updated: Date.now() }));
  }
}

// ---------- downloads ----------
// Downloads run in the engine: they continue when this window closes, resume
// when Cranium restarts and retry when the connection drops. We just poll.

let pollTimer: ReturnType<typeof setTimeout> | null = null;

export async function refreshPulls() {
  try {
    const list = await api.downloads();
    const before = state.pulls;
    const pulls: Record<string, Pull> = {};
    for (const p of list) pulls[p.name] = p;
    const finished = list.some((p) => p.state === "done" && before[p.name] && before[p.name].state !== "done");
    set({ pulls });
    if (finished) refreshModels();
  } catch {
    /* engine busy or restarting; try again next tick */
  }
}

/** Keep the download list fresh: quickly while something's downloading. */
export function watchPulls() {
  if (pollTimer) return;
  const loop = async () => {
    await refreshPulls();
    const active = Object.values(state.pulls).some(isActive);
    pollTimer = setTimeout(loop, active ? 1000 : 4000);
  };
  loop();
}

export async function pullModel(name: string) {
  await api.downloadAdd(name);
  await refreshPulls();
}

export async function pausePull(name: string) {
  await api.downloadPause(name);
  await refreshPulls();
}

/** Cancel: stop and delete what was downloaded so far (or forget a finished one). */
export async function cancelPull(name: string) {
  await api.downloadRemove(name);
  await refreshPulls();
}

export const dismissPull = cancelPull;

/** Delete a finished download's model files, then drop it from the list. */
export async function deleteDownloadedModel(name: string) {
  try {
    await api.remove(name);
  } catch (e: any) {
    // Already deleted elsewhere (e.g. from Models): just forget the entry.
    if (!/not found/i.test(e?.message ?? "")) throw e;
  }
  await api.downloadRemove(name);
  await Promise.all([refreshModels(), refreshPulls()]);
}

export async function clearFinishedPulls() {
  await api.downloadsClear();
  await refreshPulls();
}
