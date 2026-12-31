"use strict";
const assert = require("node:assert/strict");
const { make, pointers } = require("./run.cjs");
const blocked = new Set();
const m = make({ blocked });
const source = ["[A] saw [B].", "[C] saw [D].", "[E] saw [F]."];
const more = source.map((s) => s.replace("saw", "watched"));
const all = source.concat(more);
const result = m.analyze(all),
  d = result.decisions[0];
assert.equal(d.reason, null);
assert.equal(d.n, 3);
assert(result.records[0].near.some((v) => v.boosted && v.neural > v.before));
blocked.add(d.veto);
let blockedOut = m.analyze(all);
assert(!blockedOut.records.some((r) => r.near.some((v) => v.boosted)));
assert(
  blockedOut.records.every((r) => r.near.every((v) => v.before === v.neural)),
);
blocked.clear();
const dup = m.analyze([source[0], more[0], source[0], more[0]]);
assert.equal(dup.decisions[0].n, 1);
assert(dup.decisions[0].reason);
assert(m.analyze([...all, "[B] watched [A]."]).decisions[0].reverse);
assert(
  m
    .analyze(all.map((s) => s.replace(/[\[\]]/g, "")))
    .decisions.every((v) => v.reason),
);
const conflict = m.analyze([
  ...all,
  ...source.map((s) => s.replace("saw", "held")),
]);
assert(conflict.decisions.every((v) => v.reason));
assert.throws(() => m.parse("[one] only"));
assert.throws(() => pointers.rank(Array(37).fill("words")));
for (const r of pointers.rank("Marie Curie was born in Warsaw .".split(" "))) {
  const [[i, j], [a, b]] = r.spans;
  assert(i <= j && a <= b && (j < a || b < i) && Number.isFinite(r.score));
}
console.log(
  "OK: reciprocal updates, manual veto, duplicate, reversal, competing evidence, unmarked input, boundaries",
);
