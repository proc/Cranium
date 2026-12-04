// Built-in benchmark suites. Every test is graded automatically, by checking
// the answer, running the code, or verifying the constraints the prompt set.

export type Reply = {
  content: string;
  thinking: string;
  toolCalls: { name: string; args: Record<string, unknown> }[];
};

export type Grade = { score: number; notes: string[] };

export type Tool = {
  type: "function";
  function: { name: string; description: string; parameters: Record<string, unknown> };
};

export type Test = {
  id: string;
  title: string;
  prompt: string;
  system?: string;
  tools?: Tool[];
  grade: (r: Reply) => Grade;
};

export type Suite = {
  id: string;
  name: string;
  category: "Instructions" | "Tools" | "Long context";
  blurb: string;
  tests: Test[];
};

// ---------- grading helpers ----------

const pass = (ok: boolean, why: string): Grade => ({ score: ok ? 1 : 0, notes: [why] });

/** Each check is worth an equal share; notes say which failed. */
function checks(list: [boolean, string][]): Grade {
  const ok = list.filter(([b]) => b).length;
  return { score: list.length ? ok / list.length : 0, notes: list.map(([b, s]) => `${b ? "✓" : "✗"} ${s}`) };
}

/** The final answer: the last "ANSWER: x" line, or else the last line. */
export function finalAnswer(text: string): string {
  const clean = text.replace(/\*\*|__|`/g, "").replace(/<\/?[a-z_]+>/gi, " ");
  const m = [...clean.matchAll(/answer\s*[:：]\s*(.+)/gi)];
  const raw = m.length ? m[m.length - 1][1] : (clean.trim().split("\n").filter((l) => l.trim()).pop() ?? "");
  return raw
    .replace(/\\boxed\{([^}]*)\}/, "$1")
    .replace(/^[\s$]+|[\s.$!]+$/g, "")
    .trim();
}

const words = (s: string) => s.trim().split(/\s+/).filter(Boolean);
const lines = (s: string) =>
  s
    .trim()
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

/** The first JSON value in a reply (fences and chatter around it are fine). */
export function parseJson(text: string): unknown {
  const fenced = text.match(/```(?:json)?\s*\n([\s\S]*?)```/);
  const body = fenced ? fenced[1] : text;
  try {
    return JSON.parse(body.trim());
  } catch {}
  const start = body.search(/[[{]/);
  if (start < 0) throw new Error("no JSON found");
  const open = body[start];
  const close = open === "{" ? "}" : "]";
  const end = body.lastIndexOf(close);
  if (end <= start) throw new Error("no JSON found");
  return JSON.parse(body.slice(start, end + 1));
}

function jsonGrade(f: (v: any) => [boolean, string][]) {
  return (r: Reply): Grade => {
    let v: unknown;
    try {
      v = parseJson(r.content);
    } catch (e: any) {
      return pass(false, `not valid JSON: ${e?.message ?? e}`);
    }
    const only = /^\s*(```(json)?\s*)?[[{][\s\S]*[\]}]\s*(```)?\s*$/.test(r.content);
    return checks([[only, "only JSON in the reply"], ...f(v)]);
  };
}

const lc = (v: unknown) => String(v ?? "").toLowerCase();

// ---------- suites ----------

const instruction: Suite = {
  id: "instruction",
  name: "Instruction following",
  category: "Instructions",
  blurb: "Verifiable format constraints: casing, length, structure, exact wording.",
  tests: [
    {
      id: "haiku",
      title: "Lowercase haiku, no commas",
      prompt: "Write a haiku about the ocean. Use only lowercase letters, do not use any commas, and output only the three lines of the poem.",
      grade: (r) =>
        checks([
          [!/[A-Z]/.test(r.content), "no uppercase letters"],
          [!r.content.includes(","), "no commas"],
          [lines(r.content).length === 3, `exactly 3 lines (got ${lines(r.content).length})`],
        ]),
    },
    {
      id: "bullets",
      title: "Exactly five bullets",
      prompt: 'List exactly 5 benefits of regular exercise as a markdown bullet list where every line starts with "- ". Output nothing except the list.',
      grade: (r) => {
        const ls = lines(r.content);
        const b = ls.filter((l) => l.startsWith("- "));
        return checks([
          [b.length === 5, `5 bullets (got ${b.length})`],
          [b.length === ls.length, "no other text"],
        ]);
      },
    },
    {
      id: "wordcount",
      title: "40–60 words, keyword",
      prompt: 'Describe the Moon in between 40 and 60 words. Your description must include the word "crater".',
      grade: (r) => {
        const n = words(r.content).length;
        return checks([
          [n >= 40 && n <= 60, `40–60 words (got ${n})`],
          [/crater/i.test(r.content), 'mentions "crater"'],
        ]);
      },
    },
    {
      id: "yesno",
      title: "One-word answer",
      prompt: "Is the Pacific the largest ocean on Earth? Reply with only YES or NO in capital letters and nothing else.",
      grade: (r) => {
        const t = r.content.trim().replace(/[.!]$/, "");
        return checks([
          [t === "YES" || t === "NO", `only YES or NO (got "${t.slice(0, 40)}")`],
          [t === "YES", "correct"],
        ]);
      },
    },
    {
      id: "paragraphs",
      title: "Paragraph separator",
      prompt: 'Write exactly two paragraphs about coffee, separated by a line containing only "***". The first paragraph must start with the word "Coffee".',
      grade: (r) => {
        const parts = r.content.split(/^\s*\*\*\*\s*$/m).map((p) => p.trim()).filter(Boolean);
        return checks([
          [parts.length === 2, `2 paragraphs split by *** (got ${parts.length})`],
          [/^coffee\b/i.test(parts[0] ?? ""), 'starts with "Coffee"'],
        ]);
      },
    },
    {
      id: "title",
      title: "Wrapped title",
      prompt: "Suggest a title for a blog post about urban gardening. Wrap the title in double angle brackets, like <<my title>>. Output only the title.",
      grade: (r) =>
        checks([
          [/^<<[^<>\n]+>>$/.test(r.content.trim()), "only <<title>>"],
          [/<<[^<>\n]+>>/.test(r.content), "has a <<title>>"],
        ]),
    },
    {
      id: "repeat",
      title: "Repeat exactly",
      prompt: "Repeat this sentence exactly and output nothing else: The quick brown fox jumps over the lazy dog.",
      grade: (r) => pass(r.content.trim().replace(/^["']|["']$/g, "") === "The quick brown fox jumps over the lazy dog.", "exact repetition"),
    },
    {
      id: "no-e",
      title: "Lipogram",
      prompt: 'Write one sentence of at least 8 words about cats that does not contain the letter "e" anywhere (upper or lower case).',
      grade: (r) =>
        checks([
          [!/e/i.test(r.content), 'no letter "e"'],
          [words(r.content).length >= 8, `at least 8 words (got ${words(r.content).length})`],
        ]),
    },
    {
      id: "caps",
      title: "All caps, short",
      prompt: "In ALL CAPITAL LETTERS and in fewer than 30 words, explain why the sky is blue.",
      grade: (r) =>
        checks([
          [!/[a-z]/.test(r.content), "no lowercase letters"],
          [words(r.content).length < 30, `under 30 words (got ${words(r.content).length})`],
        ]),
    },
    {
      id: "ending",
      title: "Fixed ending",
      prompt: 'Explain what a CPU does in one paragraph. End your response with the exact phrase "Is there anything else I can help with?" and nothing after it.',
      grade: (r) =>
        checks([
          [r.content.trim().endsWith("Is there anything else I can help with?"), "ends with the phrase"],
          [r.content.trim().replace(/Is there anything else I can help with\?$/, "").trim().split(/\n\s*\n/).length === 1, "one paragraph"],
        ]),
    },
    {
      id: "system",
      title: "System prompt persona",
      system: "You are a pirate. Always reply in one sentence and always include the word 'arr'.",
      prompt: "What's the capital of France?",
      grade: (r) =>
        checks([
          [/\barr+\b/i.test(r.content), 'says "arr"'],
          [/paris/i.test(r.content), "answers Paris"],
          [(r.content.trim().match(/[.!?](\s|$)/g) ?? []).length <= 1, "one sentence"],
        ]),
    },
  ],
};

const JSON_ONLY = "\n\nOutput only the JSON, with no explanation.";

const structured: Suite = {
  id: "structured",
  name: "Structured output",
  category: "Instructions",
  blurb: "Extract and transform text into valid JSON with the requested shape.",
  tests: [
    {
      id: "person",
      title: "Extract a record",
      prompt: 'Extract the person from this text as a JSON object with keys "name" (string), "age" (number) and "city" (string, where they live now):\n\n"Maria Lopez, 34, recently moved to Lisbon from Madrid."' + JSON_ONLY,
      grade: jsonGrade((v) => [
        [/maria lopez/i.test(lc(v?.name)), "name"],
        [v?.age === 34, "age is the number 34"],
        [/lisbon/i.test(lc(v?.city)), "city is Lisbon"],
      ]),
    },
    {
      id: "primes",
      title: "Array of primes",
      prompt: "Return a JSON array containing the first 6 prime numbers." + JSON_ONLY,
      grade: jsonGrade((v) => [[JSON.stringify(v) === "[2,3,5,7,11,13]", "[2,3,5,7,11,13]"]]),
    },
    {
      id: "shopping",
      title: "Shopping list",
      prompt: 'Turn this into a JSON object with a key "items": an array of objects with "name" (singular, lowercase) and "qty" (number):\n\n"3 apples, a dozen eggs and 1 loaf of bread"' + JSON_ONLY,
      grade: jsonGrade((v) => {
        const items: any[] = Array.isArray(v?.items) ? v.items : [];
        const find = (n: string) => items.find((i) => lc(i?.name).includes(n));
        return [
          [items.length === 3, `3 items (got ${items.length})`],
          [find("apple")?.qty === 3, "apple × 3"],
          [find("egg")?.qty === 12, "egg × 12"],
          [find("bread")?.qty === 1 || find("loaf")?.qty === 1, "bread × 1"],
        ];
      }),
    },
    {
      id: "sentiment",
      title: "Classify reviews",
      prompt: 'Classify each review as "positive", "negative" or "neutral". Return a JSON object mapping the review id (as a string key) to its label.\n\n1: "Absolutely loved it, would buy again."\n2: "Terrible. It broke after one day."\n3: "The package arrived on Tuesday."' + JSON_ONLY,
      grade: jsonGrade((v) => [
        [lc(v?.["1"]) === "positive", "1 → positive"],
        [lc(v?.["2"]) === "negative", "2 → negative"],
        [lc(v?.["3"]) === "neutral", "3 → neutral"],
      ]),
    },
    {
      id: "csv",
      title: "CSV to JSON",
      prompt: 'Convert this CSV to a JSON array of objects. Numbers must be JSON numbers.\n\nname,score,passed\nann,91,true\nbo,47,false\ncy,75,true\n\nUse true/false booleans for "passed".' + JSON_ONLY,
      grade: jsonGrade((v) => [
        [Array.isArray(v) && v.length === 3, "3 rows"],
        [JSON.stringify(v?.[0]) === '{"name":"ann","score":91,"passed":true}', "row 1 exact"],
        [v?.[1]?.score === 47 && v?.[1]?.passed === false, "row 2 types"],
        [v?.[2]?.name === "cy" && v?.[2]?.score === 75, "row 3"],
      ]),
    },
    {
      id: "nested",
      title: "Nested schema",
      prompt: 'Describe this event as JSON matching {"title": string, "date": "YYYY-MM-DD", "attendees": [{"name": string, "role": string}], "online": boolean}:\n\n"Quarterly planning on March 3rd 2027, in person. Priya is running it and Tom will take notes."' + JSON_ONLY,
      grade: jsonGrade((v) => {
        const a: any[] = Array.isArray(v?.attendees) ? v.attendees : [];
        return [
          [typeof v?.title === "string" && /planning/i.test(v.title), "title"],
          [v?.date === "2027-03-03", "date 2027-03-03"],
          [a.length === 2 && a.every((x) => typeof x?.name === "string" && typeof x?.role === "string"), "2 attendees with name and role"],
          [v?.online === false, "online is false"],
        ];
      }),
    },
  ],
};

const TOOLS: Tool[] = [
  {
    type: "function",
    function: {
      name: "get_weather",
      description: "Get the current weather for a city.",
      parameters: {
        type: "object",
        properties: { city: { type: "string", description: "City name" }, unit: { type: "string", enum: ["celsius", "fahrenheit"] } },
        required: ["city"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search_flights",
      description: "Search for flights between two airports on a date.",
      parameters: {
        type: "object",
        properties: {
          origin: { type: "string", description: "IATA code of the departure airport" },
          destination: { type: "string", description: "IATA code of the arrival airport" },
          date: { type: "string", description: "Departure date, YYYY-MM-DD" },
        },
        required: ["origin", "destination", "date"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "calculator",
      description: "Evaluate an arithmetic expression exactly.",
      parameters: { type: "object", properties: { expression: { type: "string" } }, required: ["expression"] },
    },
  },
];

const callsTo = (r: Reply, name: string) => r.toolCalls.filter((c) => c.name === name);

const tools: Suite = {
  id: "tools",
  name: "Tool use",
  category: "Tools",
  blurb: "Function calling: picking the right tool, filling arguments, and knowing when not to.",
  tests: [
    {
      id: "weather",
      title: "Single call",
      tools: TOOLS,
      prompt: "What's the weather like in Paris right now? I want it in celsius.",
      grade: (r) => {
        const c = callsTo(r, "get_weather")[0];
        return checks([
          [!!c, "calls get_weather"],
          [/paris/i.test(lc(c?.args.city)), "city = Paris"],
          [lc(c?.args.unit) === "celsius", "unit = celsius"],
        ]);
      },
    },
    {
      id: "flights",
      title: "Several arguments",
      tools: TOOLS,
      prompt: "Find me flights from San Francisco (SFO) to New York JFK on March 14, 2027.",
      grade: (r) => {
        const c = callsTo(r, "search_flights")[0];
        return checks([
          [!!c, "calls search_flights"],
          [lc(c?.args.origin) === "sfo", "origin = SFO"],
          [lc(c?.args.destination) === "jfk", "destination = JFK"],
          [c?.args.date === "2027-03-14", "date = 2027-03-14"],
        ]);
      },
    },
    {
      id: "calc",
      title: "Choose the right tool",
      tools: TOOLS,
      prompt: "Use a tool to compute 48213 multiplied by 9177 exactly.",
      grade: (r) => {
        const c = callsTo(r, "calculator")[0];
        const e = String(c?.args.expression ?? "");
        return checks([
          [!!c, "calls calculator"],
          [e.includes("48213") && e.includes("9177"), "expression has both numbers"],
          [!callsTo(r, "get_weather").length && !callsTo(r, "search_flights").length, "no unrelated tools"],
        ]);
      },
    },
    {
      id: "parallel",
      title: "Parallel calls",
      tools: TOOLS,
      prompt: "What's the weather in Tokyo and in Berlin?",
      grade: (r) => {
        const cs = callsTo(r, "get_weather").map((c) => lc(c.args.city));
        return checks([
          [cs.some((c) => c.includes("tokyo")), "Tokyo"],
          [cs.some((c) => c.includes("berlin")), "Berlin"],
        ]);
      },
    },
    {
      id: "no-tool",
      title: "No tool needed",
      tools: TOOLS,
      prompt: "Tell me a one-line joke about cats.",
      grade: (r) =>
        checks([
          [r.toolCalls.length === 0, "doesn't call a tool"],
          [r.content.trim().length > 0, "answers in text"],
        ]),
    },
  ],
};

// ---------- long context ----------

const SUBJECTS = ["The committee", "A local farmer", "The museum", "Our neighbour", "The river authority", "A visiting scholar", "The bakery", "The town council", "An old sailor", "The library"];
const VERBS = ["reported", "noted", "observed", "remarked", "announced", "recalled", "insisted", "suggested", "wrote", "mentioned"];
const OBJECTS = [
  "that the autumn harvest was larger than expected",
  "that the bridge repairs would finish before winter",
  "that the north road floods after heavy rain",
  "that the new exhibit drew visitors from three counties",
  "that the bread prices had not changed in a decade",
  "that migrating geese arrived earlier this year",
  "that the clock tower runs four minutes slow",
  "that the market moves indoors in December",
  "that the lighthouse keeper retired in spring",
  "that the reading room is quietest on Thursdays",
];

/** Deterministic filler text of roughly `tokens` tokens. */
function haystack(tokens: number, seed: number): string[] {
  const out: string[] = [];
  let x = seed;
  const rnd = (n: number) => ((x = (x * 1103515245 + 12345) & 0x7fffffff), x % n);
  let chars = 0;
  while (chars < tokens * 5.2) {
    const s = `${SUBJECTS[rnd(10)]} ${VERBS[rnd(10)]} ${OBJECTS[rnd(10)]}.`;
    out.push(s);
    chars += s.length + 1;
  }
  return out;
}

function needle(tokens: number, depth: number, seed: number, facts: string[], question: string, grade: Test["grade"]): Omit<Test, "id" | "title"> {
  const hay = haystack(tokens, seed);
  facts.forEach((f, i) => hay.splice(Math.floor(hay.length * Math.min(0.98, depth + i * 0.25)), 0, f));
  const doc = hay.join(" ");
  return { prompt: `Read the following document carefully.\n\n<document>\n${doc}\n</document>\n\n${question}`, grade };
}

const longContext: Suite = {
  id: "long",
  name: "Long context",
  category: "Long context",
  blurb: "Find facts buried in long documents (2k–16k tokens). Needs enough context window.",
  tests: [
    { id: "n2k", title: "Needle · 2k tokens", ...needle(2000, 0.5, 1, ["The secret code for the vault is MAGENTA-7193."], "What is the secret code for the vault? Reply with only the code.", (r) => pass(r.content.includes("MAGENTA-7193"), "finds MAGENTA-7193")) },
    { id: "n4k", title: "Needle · 4k tokens", ...needle(4000, 0.15, 2, ["The password to the archive room is OSPREY-2208."], "What is the password to the archive room? Reply with only the password.", (r) => pass(r.content.includes("OSPREY-2208"), "finds OSPREY-2208")) },
    { id: "n8k", title: "Needle · 8k tokens", ...needle(8000, 0.85, 3, ["The ferry to Halden Island leaves at 6:45 every morning."], "At what time does the ferry to Halden Island leave? Reply with only the time.", (r) => pass(/6[:.]45/.test(r.content), "finds 6:45")) },
    {
      id: "hop8k",
      title: "Two facts · 8k tokens",
      ...needle(8000, 0.2, 4, ["Inspector Varga keeps her files in locker 31.", "Locker 31 contains a green umbrella and a brass key."], "What is in Inspector Varga's locker? Answer in a few words.", (r) =>
        checks([
          [/umbrella/i.test(r.content), "umbrella"],
          [/key/i.test(r.content), "brass key"],
        ]),
      ),
    },
    { id: "n16k", title: "Needle · 16k tokens", ...needle(16000, 0.6, 5, ["The winning raffle ticket number was 48151."], "What was the winning raffle ticket number? Reply with only the number.", (r) => pass(r.content.includes("48151"), "finds 48151")) },
  ],
};

export const SUITES: Suite[] = [instruction, structured, tools, longContext];
