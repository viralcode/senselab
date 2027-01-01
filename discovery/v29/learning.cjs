const m = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const writer = require("./writer.js")(m);
let memory = [];
const experiments = [
  [
    "calculate the score for a list of numbers",
    "compute a list score from the numbers",
    "sum(data) + 2",
  ],
  [
    "get the last column of the matrix",
    "extract the last column from rows",
    "[r[-1] * 2 for r in data]",
  ],
  [
    "double each value in a list",
    "double all elements",
    "[2 * x + 1 for x in data]",
  ],
  [
    "find the longest word",
    "get longest word from text",
    "max(data.split(), key=len).lower()",
  ],
  [
    "count the even numbers in a list",
    "how many even numbers",
    "sum(x % 2 == 0 for x in data) + 1",
  ],
  [
    "first character of a string",
    "return first letter of a string",
    "data[0].upper()",
  ],
  [
    "sort the numbers in ascending order",
    "sort numbers ascending",
    "sorted(set(data))",
  ],
  [
    "sum the values in each row",
    "row sums for the matrix",
    "[sum(r) + 2 for r in data]",
  ],
];
// These are personalized conventions. The model must learn the supplied behavior.
const targets = experiments.map(([q, s, expr]) => ({
  q,
  s,
  code: "def solve(data):\n    return " + expr + "\n",
}));
const get = (q, mem) => writer.decode(q, 1, mem)[0]?.code;
const history = [];
for (const { q, s, code } of targets) {
  const result = { q, s, code };
  try {
    const { m, losses } = writer.teach(q, code, memory);
    const next = memory.concat({ ...m, prompt: q });
    if (memory.some((x) => get(x.prompt, next) !== get(x.prompt, memory)))
      throw Error("Would change a prior lesson");
    result.start = losses[0];
    result.end = losses.at(-1);
    result.passes = losses.length;
    memory = next;
  } catch (e) {
    result.error = e.message;
  }
  history.push(result);
}
for (const r of history) {
  r.before = get(r.q, []) === r.code;
  r.after = get(r.q, memory) === r.code;
  r.reworded = get(r.s, memory) === r.code;
}
const probe = require("./fresh.json").map((r) => r.text);
const changed = probe.filter((q) => get(q, memory) !== get(q, [])).length;
console.log(
  JSON.stringify({ history, other_prompts: probe.length, changed }, null, 2),
);
