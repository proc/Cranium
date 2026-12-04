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
  /** Instead of `grade`: run the reply's code against these cases. */
  code?: { fn: string; cases: [unknown[], unknown][] };
  grade?: (r: Reply) => Grade;
};

export type Suite = {
  id: string;
  name: string;
  /** For table headers. */
  short: string;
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

function answerIs(expected: string | number) {
  return (r: Reply): Grade => {
    const got = finalAnswer(r.content);
    if (typeof expected === "number") {
      const n = got.replace(/,/g, "").match(/-?\d+(\.\d+)?/);
      const v = n ? parseFloat(n[0]) : NaN;
      return pass(Math.abs(v - expected) < 1e-6, `expected ${expected}, got "${got || "(nothing)"}"`);
    }
    const g = got.toLowerCase().replace(/[^a-z0-9 ]/g, "").trim();
    const e = expected.toLowerCase();
    return pass(g === e || g.split(/\s+/).includes(e), `expected "${expected}", got "${got || "(nothing)"}"`);
  };
}

function choiceIs(letter: string) {
  return (r: Reply): Grade => {
    const got = finalAnswer(r.content);
    const m = got.match(/\b([A-D])\b/) ?? got.match(/^\(?([A-D])\)?/i);
    const g = m ? m[1].toUpperCase() : "";
    return pass(g === letter, `expected ${letter}, got "${got || "(nothing)"}"`);
  };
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

const ANSWER = "\n\nThink it through, then give the final answer on its own last line as `ANSWER: <answer>`.";

const reasoning: Suite = {
  id: "reasoning",
  name: "Reasoning",
  short: "Reasoning",
  blurb: "Math word problems, logic puzzles and trick questions with one right answer.",
  tests: [
    { id: "bat-ball", title: "Bat and ball", prompt: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost?" + ANSWER, grade: answerIs(5) },
    { id: "widgets", title: "Machines and widgets", prompt: "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets?" + ANSWER, grade: answerIs(5) },
    { id: "lily", title: "Lily pads", prompt: "A patch of lily pads doubles in size every day. It takes 48 days to cover the whole lake. How many days does it take to cover half the lake?" + ANSWER, grade: answerIs(47) },
    { id: "order", title: "Ordering", prompt: "Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. Who is the second youngest? Answer with a name." + ANSWER, grade: answerIs("bob") },
    { id: "strawberry", title: "Letter count", prompt: 'How many times does the letter "r" appear in the word "strawberry"?' + ANSWER, grade: answerIs(3) },
    { id: "arith", title: "Arithmetic", prompt: "What is 17 × 24 − 13²?" + ANSWER, grade: answerIs(239) },
    { id: "minutes", title: "Elapsed time", prompt: "A train leaves at 9:40 and arrives at 13:15 the same day. How many minutes long is the trip?" + ANSWER, grade: answerIs(215) },
    { id: "sum35", title: "Multiples of 3 or 5", prompt: "What is the sum of all integers from 1 to 100 inclusive that are divisible by 3 or by 5?" + ANSWER, grade: answerIs(2418) },
    { id: "sisters", title: "Sally's sisters", prompt: "Sally (a girl) has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?" + ANSWER, grade: answerIs(1) },
    { id: "weekday", title: "Day of the week", prompt: "Today is Wednesday. What day of the week will it be 100 days from today? Answer with the day's name." + ANSWER, grade: answerIs("friday") },
    { id: "snail", title: "Snail in a well", prompt: "A snail is at the bottom of a 10 metre well. Each day it climbs up 3 metres and each night it slides back 2 metres. On which day does it reach the top?" + ANSWER, grade: answerIs(8) },
    { id: "sequence", title: "Sequence", prompt: "What number comes next: 2, 6, 12, 20, 30, ?" + ANSWER, grade: answerIs(42) },
  ],
};

const instruction: Suite = {
  id: "instruction",
  name: "Instruction following",
  short: "Instructions",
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

const CODE = "\n\nWrite it in plain JavaScript (no TypeScript, no imports). Reply with only the code in one ```javascript block.";

const coding: Suite = {
  id: "coding",
  name: "Coding",
  short: "Coding",
  blurb: "Write a JavaScript function; it's run in a sandbox against hidden test cases.",
  tests: [
    {
      id: "fizzbuzz",
      title: "FizzBuzz",
      prompt: 'Write a function `fizzBuzz(n)` that returns an array of strings for 1..n: "Fizz" for multiples of 3, "Buzz" for multiples of 5, "FizzBuzz" for both, otherwise the number as a string.' + CODE,
      code: { fn: "fizzBuzz", cases: [[[5], ["1", "2", "Fizz", "4", "Buzz"]], [[15], ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz"]], [[0], []]] },
    },
    {
      id: "palindrome",
      title: "Palindrome",
      prompt: "Write a function `isPalindrome(s)` that returns true if the string reads the same forwards and backwards, ignoring case and any character that isn't a letter or digit." + CODE,
      code: { fn: "isPalindrome", cases: [[["A man, a plan, a canal: Panama"], true], [["race a car"], false], [[""], true], [["No 'x' in Nixon"], true], [["ab2a"], false]] },
    },
    {
      id: "fib",
      title: "Fibonacci (fast)",
      prompt: "Write a function `fib(n)` returning the nth Fibonacci number, with fib(0) = 0 and fib(1) = 1. It must handle n up to 70 quickly." + CODE,
      code: { fn: "fib", cases: [[[0], 0], [[1], 1], [[10], 55], [[50], 12586269025], [[70], 190392490709135]] },
    },
    {
      id: "flatten",
      title: "Deep flatten",
      prompt: "Write a function `flatten(arr)` that flattens arbitrarily nested arrays into one array, keeping element order. Don't use Array.prototype.flat." + CODE,
      code: { fn: "flatten", cases: [[[[1, [2, [3, [4]], 5]]], [1, 2, 3, 4, 5]], [[[]], []], [[[[[]], [1], [[2, [3]]]]], [1, 2, 3]]] },
    },
    {
      id: "roman",
      title: "Roman numerals",
      prompt: 'Write a function `romanToInt(s)` that converts a Roman numeral string (like "MCMXCIV") to an integer.' + CODE,
      code: { fn: "romanToInt", cases: [[["III"], 3], [["LVIII"], 58], [["MCMXCIV"], 1994], [["IV"], 4], [["MMXXVI"], 2026]] },
    },
    {
      id: "intervals",
      title: "Merge intervals",
      prompt: "Write a function `mergeIntervals(intervals)` that takes an array of [start, end] pairs (in any order) and returns the merged, non-overlapping intervals sorted by start. Intervals that touch (e.g. [1,2] and [2,3]) merge." + CODE,
      code: { fn: "mergeIntervals", cases: [[[[[1, 3], [2, 6], [8, 10], [15, 18]]], [[1, 6], [8, 10], [15, 18]]], [[[[1, 4], [4, 5]]], [[1, 5]]], [[[[5, 6], [1, 2]]], [[1, 2], [5, 6]]], [[[]], []]] },
    },
    {
      id: "lcs",
      title: "Longest common subsequence",
      prompt: "Write a function `lcsLength(a, b)` that returns the length of the longest common subsequence of strings a and b." + CODE,
      code: { fn: "lcsLength", cases: [[["abcde", "ace"], 3], [["abc", "def"], 0], [["AGGTAB", "GXTXAYB"], 4], [["", "abc"], 0]] },
    },
    {
      id: "duration",
      title: "Parse a duration",
      prompt: 'Write a function `parseDuration(s)` that converts strings like "1h30m15s", "45m", "2h" or "90s" into a total number of seconds. Units can appear in any combination but always in h, m, s order.' + CODE,
      code: { fn: "parseDuration", cases: [[["1h30m15s"], 5415], [["45m"], 2700], [["2h"], 7200], [["90s"], 90], [["1h1s"], 3601]] },
    },
    {
      id: "topk",
      title: "Top-k frequent",
      prompt: "Write a function `topKFrequent(nums, k)` that returns the k most frequent numbers in the array, ordered by frequency (highest first); break ties by the smaller number first." + CODE,
      code: { fn: "topKFrequent", cases: [[[[1, 1, 1, 2, 2, 3], 2], [1, 2]], [[[4, 4, 5, 5, 6], 2], [4, 5]], [[[7], 1], [7]], [[[3, 3, 1, 1, 2, 2, 2], 3], [2, 1, 3]]] },
    },
    {
      id: "brackets",
      title: "Balanced brackets",
      prompt: "Write a function `isBalanced(s)` that returns true if every (, [ and { in the string is closed by the matching bracket in the right order. Other characters are ignored." + CODE,
      code: { fn: "isBalanced", cases: [[["([]{})"], true], [["([)]"], false], [["a(b[c]d)e"], true], [["(("], false], [[""], true], [["}"], false]] },
    },
  ],
};

const MC = "\n\nGive the final answer on its own last line as `ANSWER: <letter>`.";

const knowledge: Suite = {
  id: "knowledge",
  name: "Knowledge",
  short: "Knowledge",
  blurb: "Multiple-choice questions across science, history, geography and computing.",
  tests: [
    { id: "sodium", title: "Chemistry", prompt: "What is the chemical symbol for sodium?\nA) S\nB) Na\nC) So\nD) Sd" + MC, grade: choiceIs("B") },
    { id: "planet", title: "Astronomy", prompt: "Which is the largest planet in our solar system?\nA) Saturn\nB) Neptune\nC) Jupiter\nD) Earth" + MC, grade: choiceIs("C") },
    { id: "austen", title: "Literature", prompt: "Who wrote 'Pride and Prejudice'?\nA) Jane Austen\nB) Charlotte Brontë\nC) Mary Shelley\nD) George Eliot" + MC, grade: choiceIs("A") },
    { id: "atp", title: "Biology", prompt: "Which organelle produces most of a cell's ATP?\nA) Ribosome\nB) Golgi apparatus\nC) Nucleus\nD) Mitochondrion" + MC, grade: choiceIs("D") },
    { id: "bsearch", title: "Algorithms", prompt: "What is the worst-case time complexity of binary search on a sorted array?\nA) O(n)\nB) O(log n)\nC) O(n log n)\nD) O(1)" + MC, grade: choiceIs("B") },
    { id: "canberra", title: "Geography", prompt: "What is the capital of Australia?\nA) Sydney\nB) Melbourne\nC) Canberra\nD) Perth" + MC, grade: choiceIs("C") },
    { id: "berlin", title: "History", prompt: "In which year did the Berlin Wall fall?\nA) 1987\nB) 1991\nC) 1985\nD) 1989" + MC, grade: choiceIs("D") },
    { id: "http", title: "Networking", prompt: "What does the HTTP status code 404 mean?\nA) Not Found\nB) Forbidden\nC) Internal Server Error\nD) Moved Permanently" + MC, grade: choiceIs("A") },
    { id: "light", title: "Physics", prompt: "Approximately how fast does light travel in a vacuum?\nA) 3,000 km/s\nB) 30,000 km/s\nC) 300,000 km/s\nD) 3,000,000 km/s" + MC, grade: choiceIs("C") },
    { id: "photosynthesis", title: "Plant science", prompt: "Which gas do plants take in for photosynthesis?\nA) Oxygen\nB) Carbon dioxide\nC) Nitrogen\nD) Hydrogen" + MC, grade: choiceIs("B") },
  ],
};

const JSON_ONLY = "\n\nOutput only the JSON, with no explanation.";

const structured: Suite = {
  id: "structured",
  name: "Structured output",
  short: "JSON",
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
  short: "Tools",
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
  short: "Long ctx",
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

export const SUITES: Suite[] = [reasoning, instruction, coding, knowledge, structured, tools, longContext];
export const suiteById = (id: string) => SUITES.find((s) => s.id === id);
