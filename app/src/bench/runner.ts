// Runs benchmark suites against models through the engine's /api/chat, grades
// the replies and keeps the results (in localStorage) for comparison.

import { useSyncExternalStore } from "react";
import { api } from "../api";
import { uid } from "../store";
import { Grade, Reply, SUITES, Test, suiteById } from "./suites";

export type Think = "default" | "off" | "on";

export type RunConfig = {
  models: string[];
  suites: string[];
  think: Think;
  temperature: number;
  maxTokens: number;
};

export type TestResult = {
  suite: string;
  test: string;
  score: number;
  notes: string[];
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

export type ModelRun = {
  model: string;
  results: TestResult[];
  /** Set while it runs or when it was stopped before finishing. */
  incomplete?: boolean;
};

export type BenchRun = {
  id: string;
  started: number;
  finished: number | null;
  config: RunConfig;
  models: ModelRun[];
};

export type Progress = { runId: string; model: string; suite: string; test: string; done: number; total: number };

type State = { runs: BenchRun[]; progress: Progress | null; controller: AbortController | null };

const KEY = "cranium.benchmarks";
const KEEP = 40;
const MAX_TEXT = 12000;

let state: State = { runs: load(), progress: null, controller: null };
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

function load(): BenchRun[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}

function save() {
  const runs = state.runs.slice(0, KEEP);
  try {
    localStorage.setItem(KEY, JSON.stringify(runs));
  } catch {
    // Over quota: drop the oldest half and try once more.
    try {
      localStorage.setItem(KEY, JSON.stringify(runs.slice(0, Math.ceil(runs.length / 2))));
    } catch {}
  }
}

function updateRun(id: string, f: (r: BenchRun) => BenchRun) {
  set({ runs: state.runs.map((r) => (r.id === id ? f(r) : r)) });
}

export function deleteRun(id: string) {
  set({ runs: state.runs.filter((r) => r.id !== id) });
  save();
}

export function clearRuns() {
  set({ runs: state.runs.filter((r) => r.finished === null) });
  save();
}

export function stopRun() {
  state.controller?.abort();
}

// ---------- scoring ----------

/** Average score (0–1) per suite, and overall as the mean of the suites. */
export function scoresOf(m: ModelRun): { bySuite: Record<string, number>; overall: number | null } {
  const bySuite: Record<string, number> = {};
  for (const s of SUITES) {
    const rs = m.results.filter((r) => r.suite === s.id);
    if (rs.length) bySuite[s.id] = rs.reduce((a, r) => a + r.score, 0) / rs.length;
  }
  const vals = Object.values(bySuite);
  return { bySuite, overall: vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null };
}

export function speedOf(m: ModelRun) {
  const gen = m.results.reduce((a, r) => a + r.genTokens, 0);
  const genMs = m.results.reduce((a, r) => a + r.genMs, 0);
  const prompt = m.results.reduce((a, r) => a + r.promptTokens, 0);
  const promptMs = m.results.reduce((a, r) => a + r.promptMs, 0);
  const ms = m.results.reduce((a, r) => a + r.ms, 0);
  return {
    genTps: genMs > 0 ? gen / (genMs / 1000) : null,
    promptTps: promptMs > 0 ? prompt / (promptMs / 1000) : null,
    genTokens: gen,
    ms,
  };
}

// ---------- running ----------

export function testCount(suites: string[]) {
  return suites.reduce((a, id) => a + (suiteById(id)?.tests.length ?? 0), 0);
}

export async function startRun(cfg: RunConfig) {
  if (state.controller) return;
  const controller = new AbortController();
  const run: BenchRun = { id: uid(), started: Date.now(), finished: null, config: cfg, models: cfg.models.map((model) => ({ model, results: [], incomplete: true })) };
  const total = cfg.models.length * testCount(cfg.suites);
  set({ runs: [run, ...state.runs], controller, progress: { runId: run.id, model: cfg.models[0], suite: "", test: "", done: 0, total } });
  let done = 0;
  try {
    for (const model of cfg.models) {
      for (const sid of cfg.suites) {
        const suite = suiteById(sid);
        if (!suite) continue;
        for (const test of suite.tests) {
          if (controller.signal.aborted) throw new DOMException("stopped", "AbortError");
          set({ progress: { runId: run.id, model, suite: suite.name, test: test.title, done, total } });
          const result = await runTest(model, sid, test, cfg, controller.signal);
          done++;
          updateRun(run.id, (r) => ({ ...r, models: r.models.map((m) => (m.model === model ? { ...m, results: [...m.results, result] } : m)) }));
          save();
        }
      }
      updateRun(run.id, (r) => ({ ...r, models: r.models.map((m) => (m.model === model ? { ...m, incomplete: undefined } : m)) }));
    }
  } catch (e: any) {
    if (e?.name !== "AbortError") console.error(e);
  } finally {
    // Models that never started are dropped; a model cut off mid-way stays marked incomplete.
    updateRun(run.id, (r) => ({ ...r, finished: Date.now(), models: r.models.filter((m) => m.results.length > 0) }));
    set({ controller: null, progress: null });
    save();
  }
}

async function runTest(model: string, suite: string, test: Test, cfg: RunConfig, signal: AbortSignal): Promise<TestResult> {
  const messages: { role: string; content: string }[] = [];
  if (test.system) messages.push({ role: "system", content: test.system });
  messages.push({ role: "user", content: test.prompt });
  const body: Record<string, unknown> = {
    model,
    messages,
    stream: true,
    options: { temperature: cfg.temperature, num_predict: cfg.maxTokens, seed: 42 },
  };
  if (cfg.think !== "default") body.think = cfg.think === "on";
  if (test.tools) body.tools = test.tools;

  const reply: Reply = { content: "", thinking: "", toolCalls: [] };
  const base = { suite, test: test.id, promptTokens: 0, genTokens: 0, genMs: 0, promptMs: 0 };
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

  let grade: Grade;
  if (!reply.content.trim() && reply.thinking && !reply.toolCalls.length) {
    grade = { score: 0, notes: ["no answer: the model ran out of tokens while thinking (raise Max tokens)"] };
  } else if (test.code) {
    grade = await gradeCode(reply.content, test.code.fn, test.code.cases);
  } else {
    try {
      grade = test.grade ? test.grade(reply) : { score: 0, notes: ["no grader"] };
    } catch (e: any) {
      grade = { score: 0, notes: [`grader error: ${e?.message ?? e}`] };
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

const clip = (s: string) => (s.length > MAX_TEXT ? s.slice(0, MAX_TEXT) + "\n…(cut)" : s);

// ---------- code sandbox ----------

/** The code in a reply: the longest fenced block, or the whole reply. */
export function extractCode(text: string): string {
  const blocks = [...text.matchAll(/```[\w+-]*\s*\n([\s\S]*?)```/g)].map((m) => m[1]);
  const code = blocks.length ? blocks.sort((a, b) => b.length - a.length)[0] : text;
  return code.replace(/^\s*export\s+(default\s+)?/gm, "");
}

/**
 * Run model-written code in a throwaway worker with no network access, and
 * compare the function's results on each case. The code is the worker's own
 * script (not eval'd), so it works under a CSP without 'unsafe-eval'.
 */
function gradeCode(reply: string, fn: string, cases: [unknown[], unknown][]): Promise<Grade> {
  const code = extractCode(reply);
  if (!code.trim()) return Promise.resolve({ score: 0, notes: ["no code in the reply"] });
  const src = `
for (const k of ["fetch", "XMLHttpRequest", "WebSocket", "EventSource", "importScripts", "indexedDB", "caches", "BroadcastChannel", "Worker"]) {
  try { Object.defineProperty(self, k, { value: undefined }); } catch (e) {}
}
var module = { exports: {} }, exports = module.exports;
var __bench_fn;
(function () {
${code}
;__bench_fn = typeof ${fn} === "function" ? ${fn} : (typeof module.exports === "function" ? module.exports : module.exports.${fn});
})();
(function () {
  const cases = ${JSON.stringify(cases)};
  if (typeof __bench_fn !== "function") { postMessage({ fatal: "function ${fn} is not defined" }); return; }
  const norm = (v) => JSON.stringify(v, (k, x) => (typeof x === "bigint" ? Number(x) : x));
  const out = cases.map(([args, want]) => {
    try {
      const got = __bench_fn(...JSON.parse(JSON.stringify(args)));
      return { ok: norm(got) === norm(want), args, want, got: norm(got) };
    } catch (e) {
      return { ok: false, args, want, got: "threw " + (e && e.message || e) };
    }
  });
  postMessage({ out });
})();
`;
  return new Promise((resolve) => {
    let url = "";
    let w: Worker;
    const finish = (g: Grade) => {
      clearTimeout(timer);
      w?.terminate();
      URL.revokeObjectURL(url);
      resolve(g);
    };
    const timer = setTimeout(() => finish({ score: 0, notes: ["timed out after 5 s (infinite loop or too slow)"] }), 5000);
    try {
      url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
      w = new Worker(url);
    } catch (e: any) {
      return finish({ score: 0, notes: [`couldn't start the sandbox: ${e?.message ?? e}`] });
    }
    w.onerror = (e) => {
      e.preventDefault();
      finish({ score: 0, notes: [`error: ${e.message || "the code doesn't compile"}`] });
    };
    w.onmessage = (e) => {
      if (e.data.fatal) return finish({ score: 0, notes: [e.data.fatal] });
      const out: { ok: boolean; args: unknown[]; want: unknown; got: string }[] = e.data.out;
      const ok = out.filter((o) => o.ok).length;
      finish({
        score: ok / out.length,
        notes: [
          `${ok}/${out.length} test cases pass`,
          ...out.filter((o) => !o.ok).map((o) => `✗ ${fn}(${JSON.stringify(o.args).slice(1, -1)}) → ${String(o.got).slice(0, 80)}, expected ${JSON.stringify(o.want)}`),
        ],
      });
    };
  });
}
