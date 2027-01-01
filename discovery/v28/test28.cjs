const L = require("./search.js"),
  M = require("./anchor.json"),
  ask = require("./challenge.js"),
  finish = require("./exact.js");
const assert = require("node:assert/strict");
const lab = require("./adapt.js")(L, M, finish);
const pairs = [
  [
    [1, 2, 3],
    [2, 4, 6],
  ],
  [
    [4, 1],
    [8, 2],
  ],
];
const a = lab.infer(pairs);
assert.deepEqual(a.plan, [2]);
const query = ask(L, pairs, a.plan);
assert(query.some((x) => x < 0));
const extended = pairs.concat([[query, query.map((x) => 2 * Math.abs(x))]]);
const b = lab.infer(extended);
assert(b.repairs > 0);
assert.deepEqual(b.plan.reduce(L.apply, [[-2, 0, 3]]), [[4, 0, 6]]);
assert.equal(
  lab.infer([
    [[1], [2, 3]],
    [[4], [8, 9]],
  ]).code,
  "",
);
assert.throws(() =>
  lab.infer([
    [[1], [3]],
    [[1], [4]],
  ]),
);
const first = lab.learn({ history: [], delta: null }, extended);
assert(first.before > first.after);
const saved = JSON.stringify(first);
assert.throws(() =>
  lab.learn(first, [
    [[], []],
    [[1], [1]],
  ]),
);
assert.equal(JSON.stringify(first), saved);
const report = require("./exact.json");
const tricky = report.results.find((r) => r[1].initial.complete);
assert(tricky);
const xs = [
  [1, 5, 6, -5],
  [-5, 3, 4],
  [7, 0, 2, 2, 1],
  [6, 3, 6, 1],
];
const ys = tricky[0].reduce(L.apply, xs);
const r = finish(
  L,
  M,
  xs.map((v, i) => [v, ys[i]]),
  null,
);
assert.deepEqual(r.plan.reduce(L.apply, xs), ys);
