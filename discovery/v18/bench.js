"use strict";
const fs = require("fs"),
  path = require("path"),
  assert = require("node:assert/strict");
const read = (k) =>
  JSON.parse(fs.readFileSync(path.join(__dirname, k + ".json")));
const m = require("./engine.js")({
  digits: read("digits"),
  routes: read("routes"),
  decoder: read("decoder"),
});
let seed = 4718;
const random = (n) => {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return Math.floor((n * seed) / 4294967296);
};
const number = (n) =>
  BigInt(
    1 + random(9) + Array.from({ length: n - 1 }, () => random(10)).join(""),
  );
let stats = { columns: 0, integers: 0, equations: 0, expressions: 0 };
for (let op = 0; op < 3; op++)
  for (let a = 0; a < 10; a++)
    for (let b = 0; b < 10; b++)
      for (let c = 0; c < (op === 2 ? 9 : 2); c++) {
        const val = [a + b + c, a - b - c, a * b + c][op];
        assert.deepEqual(m.column(op, a, b, c), [
          ((val % 10) + 10) % 10,
          Math.abs(Math.floor(val / 10)),
        ]);
        stats.columns++;
      }
for (let i = 0; i < 1500; i++) {
  const a = number(2 + random(23)),
    b = number(2 + random(23));
  for (let [op, ans] of [
    ["+", a + b],
    ["-", a - b],
    ["*", a * b],
  ]) {
    assert.equal(m.math(String(a) + op + String(b)).answer, String(ans));
    stats.integers++;
  }
}
for (let i = 0; i < 600; i++) {
  const a = random(90) + 1,
    b = random(500),
    x = random(200) - 100,
    c = random(11);
  assert.equal(m.math(a + "x + " + b + " = " + (a * x + b)).answer, "x = " + x);
  stats.equations++;
  assert.equal(
    m.math("(" + a + "-" + b + ") * " + c + " + " + x).answer,
    String((a - b) * c + x),
  );
  stats.expressions++;
}
for (let [expr, answer] of [
  ["2/3 + 1/6", "5/6"],
  ["(1.2-2.5)*3", "-39/10"],
  ["2(x+1)=5x-10", "x = 4"],
  ["x=x", "All real numbers"],
  ["3x=3x+2", "No solution"],
  ["2^3^2", "512"],
  ["-2^2", "-4"],
  ["(2+4)/-3", "-2"],
  ["0-19", "-19"],
])
  assert.equal(m.math(expr).answer, answer);
for (let q of [
  "2/0",
  "1/(2-2)",
  "2^9999",
  "7 5",
  "x*x=16",
  "alert(1)",
  "process.exit()",
])
  assert.throws(() => m.math(q));
const programs = read("programs");
const regen = programs.map((p, i) => {
  let code = m.decode(i);
  assert.equal(code, p.code);
  return code;
});
stats.recalled = regen.length;
let prompts = read("questions");
let checks = prompts.map(([q, expected]) => {
  let got;
  try {
    got =
      typeof expected === "string"
        ? m.math(q).answer
        : m.code(q).plans.map((v) => v.lesson.key);
  } catch (e) {
    got = null;
  }
  return {
    q,
    expected,
    got,
    hit: JSON.stringify(got) === JSON.stringify(expected),
  };
});
for (let kind of ["math", "code"]) {
  const group = checks.filter(
    (r) => Array.isArray(r.expected) === (kind === "code"),
  );
  stats[kind] = {
    n: group.length,
    correct: group.filter((r) => r.hit).length,
    abstain: group.filter((r) => !r.got).length,
  };
}
const transforms = [
  "keep even numbers",
  "keep odd numbers",
  "keep positive numbers",
  "keep negative numbers",
  "square them",
  "double them",
  "reverse",
  "remove duplicates",
  "sort ascending",
  "sort descending",
  "absolute values",
  "cumulative sum",
];
const summaries = ["sum them", "count them", "sum of squares"];
let pipelines = [];
for (let a of transforms)
  for (let b of transforms)
    if (b !== a)
      for (let c of summaries) {
        const q = a + " then " + b + " then " + c;
        try {
          const p = m.code(q);
          pipelines.push([a, b, c, p.source, p.plans.map((x) => x.lesson.key)]);
        } catch (e) {
          pipelines.push([a, b, c, null, []]);
        }
      }
const work = path.join(__dirname, "../work/v18");
fs.mkdirSync(work, { recursive: true });
fs.writeFileSync(
  work + "/cases.json",
  JSON.stringify({ regen, pipelines, stats, checks }),
);
console.log(stats);
console.log(checks.filter((x) => !x.hit));
