const meta = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const writer = require(process.argv[2] || "./writer.js")(meta);
const lessons = require("../v29/learning.json").history;
const variations = [
  [
    "compute the score for numbers in the list",
    "calculate the score for a list of 3 numbers",
    "calculate the total for a list of numbers",
  ],
  [
    "last column of a matrix",
    "get the first column of the matrix",
    "get the last row of the matrix",
  ],
  [
    "double each item in the array",
    "triple each value in a list",
    "double each positive value in a list",
  ],
  ["find longest word", "find the shortest word", "find the longest sentence"],
  [
    "count even integers in the array",
    "count the odd numbers in a list",
    "sum the even numbers in a list",
  ],
  [
    "first character in text",
    "last character of a string",
    "second character of a string",
  ],
  [
    "sort the list of numbers in ascending order",
    "sort the numbers in descending order",
    "sort the numbers in ascending order without duplicates",
  ],
  [
    "sum each row",
    "sum the values in each column",
    "multiply the values in each row",
  ],
];
const mem = [];
for (const { q, code } of lessons)
  mem.push({ ...writer.teach(q, code, mem).m, prompt: q });
function check(q, i) {
  const a = writer.decode(q, 1, mem)[0],
    b = writer.decode(q, 1, [])[0];
  const key = writer.plan(q).key;
  const sim =
    key.reduce((s, v, j) => s + v * mem[i].center[j], 0) / Math.hypot(...key);
  return {
    q,
    sim: +sim.toFixed(3),
    learned: a?.code === lessons[i].code,
    changed: a?.code !== b?.code,
    active: a?.lessons,
  };
}
const probes = variations.flatMap(([alt, ...different], i) =>
  [lessons[i].s, alt, ...different].map((q, j) => ({
    ...check(q, i),
    equivalent: j < 2,
  })),
);
console.log(JSON.stringify(probes, null, 2));
