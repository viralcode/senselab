const meta = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const model = require(process.argv[2] || "./writer.js")(meta);
const tests = [
  [
    "find the smallest number in a list",
    "get minimum number from an array",
    "find the largest number in a list",
    "min(data) + 2",
  ],
  [
    "count odd integers",
    "how many odd numbers",
    "count even integers",
    "sum(x % 2 for x in data) + 2",
  ],
  [
    "get the first column of the matrix",
    "extract first column from matrix",
    "get the second column of the matrix",
    "[r[0] + 1 for r in data]",
  ],
  [
    "return the last character",
    "get last letter",
    "return the first character",
    "data[-1].upper()",
  ],
  [
    "triple each number",
    "triple every integer",
    "double each number",
    "[3 * x + 1 for x in data]",
  ],
  [
    "return the longest word",
    "get longest word",
    "return the shortest word",
    "max(data.split(), key=len).upper()",
  ],
  [
    "add 3 to each value",
    "add 3 to every item",
    "add 4 to each value",
    "[x + 3 for x in data]",
  ],
  [
    "sort numbers in descending order",
    "sort integers descending",
    "sort numbers in ascending order",
    "sorted(set(data), reverse=True)",
  ],
];
const mem = [],
  rows = [];
const get = (q, lessons) => model.decode(q, 1, lessons)[0]?.code;
for (const [q, alt, other, expr] of tests) {
  const code = "def solve(data):\n    return " + expr + "\n";
  const row = { q, alt, other, code };
  try {
    const { m } = model.teach(q, code, mem);
    mem.push({ ...m, prompt: q });
  } catch (e) {
    row.error = e.message;
  }
  rows.push(row);
}
for (const r of rows) {
  r.exact = get(r.q, mem) === r.code;
  r.reworded = get(r.alt, mem) === r.code;
  r.interference = get(r.other, mem) !== get(r.other, []);
}
console.log(JSON.stringify(rows, null, 2));
