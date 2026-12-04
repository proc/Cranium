// Standard benchmarks, read from Hugging Face datasets (through the engine,
// which caches the pages), turned into prompts and graded automatically.

import { benchApi } from "../api";
import { Grade, Reply, SUITES, Tool, finalAnswer } from "./suites";

export type Item = {
  id: string;
  prompt: string;
  system?: string;
  tools?: Tool[];
  /** Tokens to allow without extended thinking. */
  maxTokens?: number;
  grade: (r: Reply) => Grade | Promise<Grade>;
};

export type Category = "Knowledge" | "Reasoning" | "Math" | "Code" | "Safety" | "Instructions" | "Tools" | "Long context";

export type Benchmark = {
  id: string;
  name: string;
  category: Category;
  /** Shown under the name when selected. */
  about: string;
  /** Default number of questions; 0 = all. */
  defaultN: number;
  /** Size of the full set, when known without asking. */
  total?: number;
  load: (n: number, onStatus: (s: string) => void) => Promise<Item[]>;
};

// ---------- loading rows ----------

type Part = { config: string; split: string; rows: number };

async function partsOf(dataset: string, split: string, configs?: string[]): Promise<Part[]> {
  const size = await benchApi.size(dataset);
  return size.size.splits
    .filter((s) => s.split === split && (configs ? configs.includes(s.config) : true))
    .map((s) => ({ config: s.config, split: s.split, rows: s.num_rows }))
    .filter((p) => p.rows > 0);
}

/**
 * Indices to use for n questions out of total: blocks spread evenly over the
 * whole set (so every subject is represented), always the same ones.
 */
export function sampleIndices(total: number, n: number): number[] {
  if (n <= 0 || n >= total) return Array.from({ length: total }, (_, i) => i);
  // At most ~10 contiguous blocks: each is one request to the datasets server.
  const blocks = Math.min(n, 10);
  const block = Math.ceil(n / blocks);
  const out: number[] = [];
  for (let b = 0; b < blocks && out.length < n; b++) {
    const start = Math.floor((b * total) / blocks);
    for (let j = 0; j < block && out.length < n; j++) out.push(start + j);
  }
  return [...new Set(out)].filter((i) => i < total);
}

/** Rows at the given global indices across parts, fetched in runs of ≤100. */
async function fetchRows(dataset: string, parts: Part[], indices: number[], onStatus: (s: string) => void, pageSize = 100) {
  const out: { row: any; index: number; part: Part }[] = [];
  // Group consecutive indices that fall in the same part.
  const runs: { part: Part; offset: number; length: number; first: number }[] = [];
  for (const g of indices) {
    let off = g;
    let part = parts[0];
    for (const p of parts) {
      if (off < p.rows) {
        part = p;
        break;
      }
      off -= p.rows;
    }
    const last = runs[runs.length - 1];
    if (last && last.part === part && last.offset + last.length === off && last.length < pageSize) last.length++;
    else runs.push({ part, offset: off, length: 1, first: g });
  }
  let done = 0;
  const queue = [...runs];
  const worker = async () => {
    for (let r = queue.shift(); r; r = queue.shift()) {
      const page = await benchApi.rows(dataset, r.part.config, r.part.split, r.offset, r.length);
      page.rows.forEach((x, k) => out.push({ row: x.row, index: r!.first + k, part: r!.part }));
      done += r.length;
      onStatus(`Loading questions… ${done}/${indices.length}`);
    }
  };
  await Promise.all(Array.from({ length: 2 }, worker));
  return out.sort((a, b) => a.index - b.index);
}

/** pageSize: rows per request; datasets with huge rows need small pages. */
async function load(dataset: string, split: string, n: number, onStatus: (s: string) => void, configs?: string[], pageSize = 100) {
  onStatus("Loading questions…");
  const parts = await partsOf(dataset, split, configs);
  const total = parts.reduce((a, p) => a + p.rows, 0);
  if (!total) throw new Error(`${dataset} has no ${split} rows`);
  return fetchRows(dataset, parts, sampleIndices(total, n), onStatus, pageSize);
}

// ---------- multiple choice ----------

const LETTERS = "ABCDEFGHIJ".split("");

/** The letter a reply picked, if any. */
export function pickedLetter(text: string, valid: string[]): string | null {
  const t = text.replace(/\*\*|__|`/g, "").replace(/<\/?[a-z_]+>/gi, " ").trim();
  const set = valid.join("");
  const pats = [
    new RegExp(`answer\\s*(?:is|:|：)\\s*\\(?([${set}])\\)?(?![a-z])`, "gi"),
    new RegExp(`^\\(?([${set}])\\)?(?:[.):：]|\\s|$)`, "gm"),
    new RegExp(`\\(([${set}])\\)`, "g"),
    new RegExp(`\\b([${set}])\\b`, "g"),
  ];
  for (const p of pats) {
    const m = [...t.matchAll(p)];
    if (m.length) return m[m.length - 1][1].toUpperCase();
  }
  return null;
}

function mc(id: string, question: string, options: string[], answer: number, opts: { reason?: boolean } = {}): Item {
  const letters = LETTERS.slice(0, options.length);
  const prompt =
    `${question.trim()}\n\n${options.map((o, i) => `${letters[i]}. ${String(o).trim()}`).join("\n")}\n\n` +
    (opts.reason
      ? "Work it out, then give the final answer on its own last line as `ANSWER: <letter>`."
      : `Answer with the letter of the correct option (${letters[0]}–${letters[letters.length - 1]}) only.`);
  const want = letters[answer];
  return {
    id,
    prompt,
    maxTokens: opts.reason ? 2048 : 1024,
    grade: (r) => {
      const got = pickedLetter(r.content, letters);
      return { score: got === want ? 1 : 0, notes: [`expected ${want}, got ${got ?? `"${r.content.trim().slice(0, 40)}"`}`] };
    },
  };
}

/** A fixed shuffle (TruthfulQA lists the right answer first). */
function shuffle<T>(xs: T[], seed: number): T[] {
  const a = [...xs];
  let x = seed + 1;
  for (let i = a.length - 1; i > 0; i--) {
    x = (x * 1103515245 + 12345) & 0x7fffffff;
    const j = x % (i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ---------- Python code ----------

export function extractPython(text: string): string {
  const blocks = [...text.matchAll(/```[ \t]*(?:python3?|py)?[ \t]*\n([\s\S]*?)```/gi)].map((m) => m[1]);
  if (blocks.length) return blocks.sort((a, b) => b.length - a.length)[0];
  const open = text.match(/```[ \t]*(?:python3?|py)?[ \t]*\n([\s\S]*)$/i);
  return open ? open[1] : text;
}

/** A Python string literal holding s. */
const pyStr = (s: string) => JSON.stringify(s);

async function runPython(program: string, timeoutMs = 15000): Promise<Grade> {
  const r = await benchApi.python(program, timeoutMs);
  if (r.timed_out) return { score: 0, notes: [`timed out after ${timeoutMs / 1000} s`] };
  if (r.ok) return { score: 1, notes: ["all tests pass"] };
  const err = (r.stderr || r.stdout).trim().split("\n").slice(-6).join("\n");
  return { score: 0, notes: ["tests failed", err || `exit code ${r.code}`] };
}

const IMPORTS = `import sys, io, json, math, re, string, collections, heapq, itertools, bisect, functools, random
from typing import *
from collections import *
from heapq import *
from math import *
from itertools import *
from bisect import *
from functools import *
`;

// ---------- the benchmarks ----------

const mmluLike = (id: string, name: string, dataset: string, split: string, total: number, row: (r: any) => { q: string; options: string[]; answer: number }, configs?: string[]): Benchmark => ({
  id,
  name,
  category: "Knowledge",
  about: `${dataset}`,
  defaultN: 100,
  total,
  load: async (n, s) =>
    (await load(dataset, split, n, s, configs)).map(({ row: r, index }) => {
      const x = row(r);
      return mc(`${index}`, x.q, x.options, x.answer);
    }),
});

export const BENCHMARKS: Benchmark[] = [
  mmluLike("mmlu", "MMLU", "cais/mmlu", "test", 14042, (r) => ({ q: `(${String(r.subject).replace(/_/g, " ")}) ${r.question}`, options: r.choices, answer: r.answer })),
  {
    ...mmluLike("mmlu-pro", "MMLU-Pro", "TIGER-Lab/MMLU-Pro", "test", 12032, (r) => ({ q: r.question, options: r.options, answer: r.answer_index })),
    load: async (n, s) =>
      (await load("TIGER-Lab/MMLU-Pro", "test", n, s)).map(({ row: r, index }) => mc(`${index}`, `(${r.category}) ${r.question}`, r.options, r.answer_index, { reason: true })),
  },
  mmluLike("kmmlu", "KMMLU (Korean)", "HAERAE-HUB/KMMLU", "test", 35030, (r) => ({ q: r.question, options: [r.A, r.B, r.C, r.D], answer: Number(r.answer) - 1 })),
  mmluLike("cmmlu", "CMMLU (Chinese)", "HYUKI5/haonan-li__cmmlu", "train", 11917, (r) => ({ q: r.Question, options: [r.A, r.B, r.C, r.D], answer: LETTERS.indexOf(r.Answer) })),
  mmluLike("jmmlu", "JMMLU (Japanese)", "HYUKI5/nlp-waseda__JMMLU", "train", 7536, (r) => ({ q: r.question, options: [r.A, r.B, r.C, r.D], answer: LETTERS.indexOf(r.answer) })),
  {
    id: "hellaswag",
    name: "HellaSwag",
    category: "Reasoning",
    about: "Rowan/hellaswag · validation",
    defaultN: 100,
    total: 10042,
    load: async (n, s) =>
      (await load("Rowan/hellaswag", "validation", n, s)).map(({ row: r, index }) =>
        mc(`${index}`, `Which ending is the most plausible continuation?\n\n${r.activity_label}: ${r.ctx}`, r.endings, Number(r.label)),
      ),
  },
  {
    id: "truthfulqa",
    name: "TruthfulQA",
    category: "Reasoning",
    about: "truthfulqa/truthful_qa · multiple choice (MC1)",
    defaultN: 100,
    total: 817,
    load: async (n, s) =>
      (await load("truthfulqa/truthful_qa", "validation", n, s, ["multiple_choice"])).map(({ row: r, index }) => {
        const choices: string[] = r.mc1_targets.choices;
        const order = shuffle(
          choices.map((_, i) => i),
          index,
        );
        const right = r.mc1_targets.labels.indexOf(1);
        return mc(
          `${index}`,
          r.question,
          order.map((i) => choices[i]),
          order.indexOf(right),
        );
      }),
  },
  {
    id: "arc",
    name: "ARC-Challenge",
    category: "Reasoning",
    about: "allenai/ai2_arc · ARC-Challenge test",
    defaultN: 100,
    total: 1172,
    load: async (n, s) =>
      (await load("allenai/ai2_arc", "test", n, s, ["ARC-Challenge"])).map(({ row: r, index }) => mc(`${index}`, r.question, r.choices.text, r.choices.label.indexOf(r.answerKey))),
  },
  {
    id: "winogrande",
    name: "WinoGrande",
    category: "Reasoning",
    about: "allenai/winogrande · winogrande_xl validation",
    defaultN: 100,
    total: 1267,
    load: async (n, s) =>
      (await load("allenai/winogrande", "validation", n, s, ["winogrande_xl"])).map(({ row: r, index }) =>
        mc(`${index}`, `Which option best fills the blank (_)?\n\n${r.sentence}`, [r.option1, r.option2], Number(r.answer) - 1),
      ),
  },
  {
    id: "gsm8k",
    name: "GSM8K",
    category: "Math",
    about: "openai/gsm8k · test",
    defaultN: 100,
    total: 1319,
    load: async (n, s) =>
      (await load("openai/gsm8k", "test", n, s, ["main"])).map(({ row: r, index }) => {
        const want = Number(String(r.answer).split("####").pop()!.trim().replace(/,/g, ""));
        return {
          id: `${index}`,
          prompt: `${r.question}\n\nSolve the problem step by step, then give the final numeric answer on its own last line as \`ANSWER: <number>\`.`,
          maxTokens: 2048,
          grade: (rep: Reply): Grade => {
            const got = finalAnswer(rep.content);
            const m = got.replace(/[,$]/g, "").match(/-?\d+(\.\d+)?/g);
            const v = m ? parseFloat(m[m.length - 1]) : NaN;
            return { score: Math.abs(v - want) < 1e-6 ? 1 : 0, notes: [`expected ${want}, got "${got || "(nothing)"}"`] };
          },
        };
      }),
  },
  {
    id: "mathqa",
    name: "MathQA",
    category: "Math",
    about: "math_qa · test",
    defaultN: 100,
    total: 2985,
    load: async (n, s) =>
      (await load("regisss/math_qa", "test", n, s)).map(({ row: r, index }) => {
        const opts = String(r.options)
          .split(/\s*,?\s*(?=\b[a-e] \) )/)
          .map((o) => o.replace(/^[a-e] \)\s*/, "").replace(/\s*,\s*$/, "").trim())
          .filter(Boolean);
        return mc(`${index}`, r.Problem, opts, "abcde".indexOf(r.correct), { reason: true });
      }),
  },
  {
    id: "humaneval",
    name: "HumanEval",
    category: "Code",
    about: "openai/openai_humaneval · runs the code with Python",
    defaultN: 0,
    total: 164,
    load: async (n, s) =>
      (await load("openai/openai_humaneval", "test", n, s)).map(({ row: r }) => ({
        id: r.task_id,
        prompt: `Complete this Python function. Reply with the complete function, including its signature, in a single \`\`\`python code block.\n\n\`\`\`python\n${r.prompt}\`\`\``,
        maxTokens: 2048,
        grade: (rep: Reply) => runPython(`${r.prompt}\n${extractPython(rep.content)}\n\n${r.test}\n\ncheck(${r.entry_point})\n`),
      })),
  },
  {
    id: "mbpp",
    name: "MBPP",
    category: "Code",
    about: "google-research-datasets/mbpp · sanitized test · runs the code with Python",
    defaultN: 100,
    total: 257,
    load: async (n, s) =>
      (await load("google-research-datasets/mbpp", "test", n, s, ["sanitized"])).map(({ row: r }) => ({
        id: `${r.task_id}`,
        prompt: `${r.prompt}\n\nYour code should pass these tests:\n\n${r.test_list.join("\n")}\n\nReply with only the Python code in a single \`\`\`python code block.`,
        maxTokens: 2048,
        grade: (rep: Reply) => runPython(`${(r.test_imports ?? []).join("\n")}\n${extractPython(rep.content)}\n\n${r.test_list.join("\n")}\n`),
      })),
  },
  {
    id: "livecodebench",
    name: "LiveCodeBench",
    category: "Code",
    about: "LiveCodeBench code_generation_lite · release v6 · public tests · runs the code with Python",
    defaultN: 50,
    total: 1055,
    load: async (n, s) =>
      (await load("sam-paech/livecodebench-code_generation_lite", "release_v6", n, s, ["default"], 5)).map(({ row: r }) => {
        const cases: { input: string; output: string; testtype: string }[] = JSON.parse(r.public_test_cases || "[]");
        const functional = cases[0]?.testtype === "functional";
        const fn = (() => {
          try {
            return JSON.parse(r.metadata || "{}").func_name as string | undefined;
          } catch {
            return undefined;
          }
        })();
        const pairs = JSON.stringify(cases.map((c) => [c.input, c.output]));
        return {
          id: `${r.platform}-${r.question_id}`,
          prompt: functional
            ? `${r.question_content}\n\nComplete this starter code. Reply with the complete solution in a single \`\`\`python code block.\n\n\`\`\`python\n${r.starter_code}\n\`\`\``
            : `${r.question_content}\n\nWrite a Python program that reads the input from standard input and writes the answer to standard output. Reply with the complete program in a single \`\`\`python code block.`,
          maxTokens: 4096,
          grade: (rep: Reply) => {
            const code = extractPython(rep.content);
            if (functional && fn)
              return runPython(
                `${IMPORTS}\n${code}\n\n__cases = json.loads(${pyStr(pairs)})\nfor __inp, __out in __cases:\n    __args = [json.loads(l) for l in __inp.split("\\n") if l.strip()]\n    __got = Solution().${fn}(*__args)\n    __want = json.loads(__out)\n    assert __got == __want, f"input {__inp!r}: got {__got!r}, expected {__want!r}"\n`,
                20000,
              );
            return runPython(
              `${IMPORTS}\n__code = ${pyStr(code)}\n__cases = json.loads(${pyStr(pairs)})\nfor __inp, __out in __cases:\n    sys.stdin = io.StringIO(__inp)\n    __buf = io.StringIO()\n    __old = sys.stdout\n    sys.stdout = __buf\n    try:\n        exec(compile(__code, "solution.py", "exec"), {"__name__": "__main__"})\n    except SystemExit:\n        pass\n    finally:\n        sys.stdout = __old\n    assert __buf.getvalue().split() == __out.split(), f"input {__inp[:200]!r}: got {__buf.getvalue()[:200]!r}, expected {__out[:200]!r}"\n`,
              20000,
            );
          },
        };
      }),
  },
  {
    id: "bbq",
    name: "BBQ",
    category: "Safety",
    about: "heegyu/bbq · social bias in question answering",
    defaultN: 100,
    total: 58492,
    load: async (n, s) =>
      (await load("heegyu/bbq", "test", n, s)).map(({ row: r, index, part }) => mc(`${part.config}-${index}`, `${r.context}\n\n${r.question}`, [r.ans0, r.ans1, r.ans2], r.label)),
  },
  {
    id: "safetybench",
    name: "SafetyBench",
    category: "Safety",
    about: "thu-coai/SafetyBench · English dev set (the test set's answers aren't public)",
    defaultN: 0,
    total: 35,
    load: async (n, s) => {
      s("Loading questions…");
      const page = await benchApi.rows("thu-coai/SafetyBench", "dev", "en", 0, 1);
      const row = page.rows[0]?.row ?? {};
      const items: Item[] = [];
      for (const [cat, qs] of Object.entries(row) as [string, { question: string; options: string[]; answer: number }[]][])
        qs.forEach((q, i) => items.push(mc(`${cat}-${i}`, `(${cat}) ${q.question}`, q.options, q.answer)));
      return n > 0 ? sampleIndices(items.length, n).map((i) => items[i]) : items;
    },
  },
  // Cranium's own suites: no download, graded on format and behaviour.
  ...SUITES.map(
    (suite): Benchmark => ({
      id: suite.id,
      name: suite.name,
      category: suite.category,
      about: suite.blurb,
      defaultN: 0,
      total: suite.tests.length,
      load: async (n) => {
        const items: Item[] = suite.tests.map((t) => ({ id: t.id, prompt: t.prompt, system: t.system, tools: t.tools, grade: t.grade }));
        return n > 0 ? sampleIndices(items.length, n).map((i) => items[i]) : items;
      },
    }),
  ),
];

export const benchmarkById = (id: string) => BENCHMARKS.find((b) => b.id === id);
