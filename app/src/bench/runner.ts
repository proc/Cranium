// Runs benchmarks against a model through the engine's /api/chat, a batch of
// questions at a time, grades the replies and saves runs in the engine.

import { useSyncExternalStore } from "react";
import { api, benchApi } from "../api";
import { uid } from "../store";
import { Item, benchmarkById } from "./datasets";
import { Grade, Reply } from "./suites";

export type RunConfig = {
  model: string;
  batch: number;
  think: boolean;
  /** Benchmarks and how many questions each (0 = all). */
  benches: { id: string; n: number }[];
};

export type Result = {
  bench: string;
  item: string;
  score: number;
  notes: string[];
  prompt: string;
  content: string;
  thinking?: string;
  toolCalls?: Reply["toolCalls"];
  error?: string;
  promptTokens: number;
  genTokens: number;
  genMs: number;
  promptMs: number;
  ms: number;
};

export type BenchRun = {
  id: string;
  started: number;
  finished: number | null;
  config: RunConfig;
  results: Result[];
  /** Benchmarks that couldn't run (dataset unreachable, no Python…). */
  failed?: Record<string, string>;
  stopped?: boolean;
};

export type Progress = { runId: string; bench: string; status: string; done: number; total: number; overall: [number, number] };

type State = { runs: BenchRun[]; loaded: boolean; progress: Progress | null; controller: AbortController | null };

const MAX_TEXT = 6000;

let state: State = { runs: [], loaded: false, progress: null, controller: null };
const listeners = new Set<() => void>();

function set(p: Partial<State>) {
  state = { ...state, ...p };
  listeners.forEach((l) => l());
}

export function useBench<T>(sel: (s: State) => T): T {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => sel(state),
  );
}

export async function loadRuns() {
  if (state.loaded) return;
  try {
    const runs = (await benchApi.runs()) as BenchRun[];
    set({ runs: [...state.runs.filter((r) => !runs.some((x) => x.id === r.id)), ...runs], loaded: true });
  } catch (e) {
    console.error("loading benchmark runs failed", e);
    set({ loaded: true });
  }
}

function updateRun(id: string, f: (r: BenchRun) => BenchRun) {
  set({ runs: state.runs.map((r) => (r.id === id ? f(r) : r)) });
}

// Saving a big run on every answer would be wasteful: at most every 3 s.
const saveTimers: Record<string, number> = {};
function save(id: string, now = false) {
  clearTimeout(saveTimers[id]);
  const go = () => {
    const run = state.runs.find((r) => r.id === id);
    if (run) benchApi.saveRun(id, run).catch((e) => console.error("saving benchmark run failed", e));
  };
  if (now) go();
  else saveTimers[id] = window.setTimeout(go, 3000);
}

export async function deleteRun(id: string) {
  await benchApi.deleteRun(id);
  set({ runs: state.runs.filter((r) => r.id !== id) });
}

export function stopRun() {
  state.controller?.abort();
}

// ---------- scoring ----------

/** Accuracy (0–1) per benchmark and how many questions it covered. */
export function scoresOf(results: Result[]) {
  const by: Record<string, { score: number; n: number; ms: number }> = {};
  for (const r of results) {
    const e = (by[r.bench] ??= { score: 0, n: 0, ms: 0 });
    e.score += r.score;
    e.n++;
    e.ms += r.ms;
  }
  for (const e of Object.values(by)) e.score /= e.n;
  const vals = Object.values(by).map((e) => e.score);
  return { by, overall: vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null };
}

export function speedOf(results: Result[]) {
  const sum = (f: (r: Result) => number) => results.reduce((a, r) => a + f(r), 0);
  const genMs = sum((r) => r.genMs);
  const promptMs = sum((r) => r.promptMs);
  return {
    genTps: genMs > 0 ? sum((r) => r.genTokens) / (genMs / 1000) : null,
    promptTps: promptMs > 0 ? sum((r) => r.promptTokens) / (promptMs / 1000) : null,
    genTokens: sum((r) => r.genTokens),
  };
}

// ---------- running ----------

export async function startRun(cfg: RunConfig) {
  if (state.controller) return;
  const controller = new AbortController();
  const signal = controller.signal;
  const run: BenchRun = { id: uid().replace(/[^a-z0-9]/gi, ""), started: Date.now(), finished: null, config: cfg, results: [] };
  set({ runs: [run, ...state.runs], controller });
  const benches = cfg.benches.filter((b) => benchmarkById(b.id));
  const progress = (p: Omit<Progress, "runId" | "overall">, i: number) =>
    set({ progress: { runId: run.id, ...p, overall: [i, benches.length] } });

  try {
    for (const [i, b] of benches.entries()) {
      const bench = benchmarkById(b.id)!;
      if (signal.aborted) break;
      progress({ bench: bench.name, status: "Loading questions…", done: 0, total: 0 }, i);
      let items: Item[];
      try {
        items = await bench.load(b.n, (status) => progress({ bench: bench.name, status, done: 0, total: 0 }, i));
      } catch (e: any) {
        updateRun(run.id, (r) => ({ ...r, failed: { ...r.failed, [bench.id]: String(e?.message ?? e) } }));
        continue;
      }
      let done = 0;
      const queue = [...items];
      const worker = async () => {
        for (let item = queue.shift(); item && !signal.aborted; item = queue.shift()) {
          let result: Result;
          try {
            result = await runItem(bench.id, item, cfg, signal);
          } catch (e: any) {
            if (e?.name === "AbortError") return;
            throw e;
          }
          done++;
          updateRun(run.id, (r) => ({ ...r, results: [...r.results, result] }));
          progress({ bench: bench.name, status: "", done, total: items.length }, i);
          save(run.id);
        }
      };
      progress({ bench: bench.name, status: "", done: 0, total: items.length }, i);
      await Promise.all(Array.from({ length: Math.max(1, cfg.batch) }, worker));
    }
  } catch (e: any) {
    if (e?.name !== "AbortError") console.error(e);
  } finally {
    updateRun(run.id, (r) => ({ ...r, finished: Date.now(), stopped: signal.aborted || undefined }));
    set({ controller: null, progress: null });
    save(run.id, true);
  }
}

async function runItem(bench: string, item: Item, cfg: RunConfig, signal: AbortSignal): Promise<Result> {
  const messages: { role: string; content: string }[] = [];
  if (item.system) messages.push({ role: "system", content: item.system });
  messages.push({ role: "user", content: item.prompt });
  const body: Record<string, unknown> = {
    model: cfg.model,
    messages,
    stream: true,
    think: cfg.think,
    options: { temperature: 0, seed: 42, num_predict: cfg.think ? 16384 : (item.maxTokens ?? 2048) },
  };
  if (item.tools) body.tools = item.tools;

  const reply: Reply = { content: "", thinking: "", toolCalls: [] };
  const base = { bench, item: item.id, prompt: clip(item.prompt), promptTokens: 0, genTokens: 0, genMs: 0, promptMs: 0 };
  const t0 = performance.now();
  try {
    const events = await api.chat(body, signal);
    for await (const ev of events) {
      const m = ev.message ?? {};
      if (m.content) reply.content += m.content;
      if (m.thinking) reply.thinking += m.thinking;
      for (const c of m.tool_calls ?? []) {
        let args = c.function?.arguments ?? {};
        if (typeof args === "string") {
          try {
            args = JSON.parse(args);
          } catch {
            args = { _raw: args };
          }
        }
        reply.toolCalls.push({ name: c.function?.name ?? "", args });
      }
      if (ev.done) {
        base.promptTokens = ev.prompt_eval_count ?? 0;
        base.promptMs = (ev.prompt_eval_duration ?? 0) / 1e6;
        base.genTokens = ev.eval_count ?? 0;
        base.genMs = (ev.eval_duration ?? 0) / 1e6;
      }
    }
  } catch (e: any) {
    if (e?.name === "AbortError") throw e;
    return { ...base, score: 0, notes: ["request failed"], content: clip(reply.content), error: String(e?.message ?? e), ms: performance.now() - t0 };
  }
  const ms = performance.now() - t0;

  // Models that think inline (no separate channel) leave <think>…</think> in the reply.
  reply.content = reply.content.replace(/^[\s\S]*?<\/think>/, "").trim() || reply.content;
  let grade: Grade;
  if (!reply.content.trim() && reply.thinking && !reply.toolCalls.length) {
    grade = { score: 0, notes: ["no answer: the model ran out of tokens while thinking"] };
  } else {
    try {
      grade = await item.grade(reply);
    } catch (e: any) {
      grade = { score: 0, notes: [`grading failed: ${e?.message ?? e}`] };
    }
  }
  return {
    ...base,
    score: grade.score,
    notes: grade.notes,
    content: clip(reply.content),
    thinking: reply.thinking ? clip(reply.thinking) : undefined,
    toolCalls: reply.toolCalls.length ? reply.toolCalls : undefined,
    ms,
  };
}

const clip = (s: string) => (s.length > MAX_TEXT ? s.slice(0, MAX_TEXT / 2) + "\n…\n" + s.slice(-MAX_TEXT / 2) : s);
