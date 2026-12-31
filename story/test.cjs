const { model: m, writer } = require("./generate.cjs");
const assert = require("node:assert/strict");
let word = 0,
  topic = 0;
const tests = require("./fixtures.json");
for (const row of tests) {
  const feed = m.decoder();
  let out;
  row.ids.forEach((id, j) => (out = feed(id, j === row.ids.length - 1)));
  const plan = m.plan(row.ids);
  assert.deepEqual(
    plan.peers.map((p) => p.row),
    row.peers,
  );
  row.indices.forEach(
    (id, i) => (word = Math.max(word, Math.abs(out[id] - row.logits[i]))),
  );
  if (plan.q.length)
    row.topic.forEach(
      (t, i) => (topic = Math.max(topic, Math.abs(plan.topic[i + 1] - t))),
    );
}
console.log({ cases: tests.length, maxLogitError: word, maxPlanError: topic });
assert(word < 0.001 && topic < 0.0001);
assert.throws(() => m.encode("   "));
assert.throws(() => m.encode("a ".repeat(500)));
let a = writer.run("The little dog was hungry.", { seed: 5, limit: 10 });
assert.deepEqual(
  a,
  writer.run("The little dog was hungry.", { seed: 5, limit: 10 }),
);
assert.equal(writer.run("A.", { limit: 6 }).changes, 0);
console.log("Determinism, input limits, fallback and Python parity passed.");
