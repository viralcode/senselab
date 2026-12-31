"use strict";
const assert = require("node:assert/strict");
const L = require("./learning.js"),
  W = require("./worlds.js"),
  R = require("./research.js");
const { run, split } = require("./benchmark.js");
assert.equal(L.rules.length, 162);
// Verify every trainable coordinate of three interacting networks and six directed edges.
let maxError = 0;
for (const trust of [0.68, 0.99]) {
  const m = new L.Brain(123);
  m.add(m.create(40));
  const r = { x: 28, y: +(trust > 0.8), trust };
  const check = [],
    eps = 1e-5;
  const cost = () => L.loss(m.predict(r.x).p, r);
  for (const node of m.nodes)
    for (const vec of [node.w, node.links])
      for (const key of Object.keys(vec)) {
        const initial = vec[key];
        vec[key] = initial + eps;
        const plus = cost();
        vec[key] = initial - eps;
        const minus = cost();
        vec[key] = initial;
        check.push({ vec, key, initial, grad: (plus - minus) / (2 * eps) });
      }
  assert.equal(check.length, 285);
  m.train(r, 0.1);
  for (const { vec, key, initial, grad } of check)
    maxError = Math.max(maxError, Math.abs(grad - (initial - vec[key]) / 0.1));
}
assert.ok(maxError < 1e-8);
const cut = new L.Brain(37, "stop"),
  full = new L.Brain(37),
  iso = new L.Brain(37, "isolated");
const row = { x: 4, y: 1, trust: 0.99 };
assert.equal(cut.predict(4).p, full.predict(4).p);
for (const m of [cut, full, iso]) m.train(row);
assert.notDeepEqual(cut.nodes[0].w, full.nodes[0].w);
assert.equal(iso.nodes[0].links[1], 0.22);
assert.notEqual(full.nodes[0].links[1], 0.22);
const m = new L.Brain(1);
for (let x = 0; x < 7; x++)
  m.learn({ x, y: +(m.predict(x).p < 0.5), trust: 0.99 });
assert.ok(m.pending);
for (const x of [3, 2, 7, 7, 8, 9, 10, 11]) m.learn({ ...row, x });
assert.equal(m.pending.count, 5);
assert.equal(m.nodes.length, 2);
m.learn({ ...row, x: 12 });
assert.equal(m.pending, null);
assert.throws(() => m.learn({ ...row, x: 64 }));
for (let seed = 200; seed < 230; seed++) {
  const { pool, pairs } = split(seed);
  assert.equal(pool.length, 40);
  assert.equal(new Set([...pool, ...pairs.flat()]).size, 64);
  for (const [a, b] of pairs) assert.equal(a ^ b, 1 << (seed % 6));
}
for (let w = 0; w < 7; w++) {
  const a = run(w, 202, "active");
  const g = new R.Guard(Math.imul(202 + 151, 857));
  for (const [i, [x, y, trust]] of a.log.entries()) {
    assert.ok(!a.xs.includes(x));
    const r = W.observe(w, 202, x, i);
    assert.deepEqual([y, trust], [r.y, r.trust]);
    const prior = g.predict(x).p;
    assert.equal(prior, g.learn(r).p);
    assert.ok(prior >= 0 && prior <= 1);
    assert.ok(g.full.nodes.length <= L.cap);
  }
  assert.deepEqual(
    a.tests.at(-1).predictions.full,
    a.xs.map((x) => g.full.predict(x).p),
  );
  const restored = R.Guard.restore(JSON.parse(JSON.stringify(g)));
  for (const x of W.all) assert.deepEqual(restored.predict(x), g.predict(x));
}
assert.ok(
  W.all.some((x) => W.oracle(6, 201, x, 23) !== W.oracle(6, 201, x, 24)),
);
for (const x of W.all)
  assert.equal(W.oracle(6, 201, x, 23), W.oracle(6, 201, x, 48));
console.log("Checks passed. Maximum absolute derivative error", maxError);
