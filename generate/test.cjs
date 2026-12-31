const assert = require("node:assert/strict"),
  api = require("./engine.js");
require("./checkpoint.js");
const model = api.makeModel(globalThis.senseCheckpoint);
delete globalThis.senseCheckpoint;
const refs = require("./fixtures.json");
let error = 0,
  impact = 0;
for (const ref of refs) {
  const prompt = ref.words
    .map((w) => model.vocab[w] || "")
    .join(" ")
    .replaceAll("<unk>", "zzqqxx");
  const st = model.state(prompt);
  assert.deepEqual(st.ctx, ref.words);
  const { base, p, peers, share } = st.next(true);
  assert.deepEqual(
    peers.map((n) => n.p),
    ref.peers,
  );
  const ab = st.next(false);
  assert.deepEqual(ab.p, base);
  assert(Math.abs(p.reduce((v, w) => v + w, 0) - 1) < 1e-8);
  for (let j = 0; j < 8; j++) {
    let id = ref.ids[j];
    error = Math.max(error, Math.abs(p[id] - ref.weights[j]), Math.abs(base[id] - ref.base[j]));
  }
  error = Math.max(error, Math.abs(share - ref.share));
  if (share > 0) impact++;
}
assert(error < 0.00005 && impact > 0);
console.log(JSON.stringify({ fixtures: refs.length, with_peers: impact, max_absolute_error: error }));
// Exercise the guard on a known, all-in-vocabulary training sequence.
const testWords = "in the beginning god created the heavens and the earth";
const prefix = model.state(testWords.split(" ").slice(0, 8).join(" "));
const blocked = prefix.next(false).banned;
assert(blocked.has(model.vocab.indexOf("the")));
const distribution = new Float64Array(12288);
distribution[model.vocab.indexOf("the")] = 0.99;
distribution[model.vocab.indexOf("moon")] = 0.01;
assert.equal(model.vocab[api.sample(distribution, prefix.ctx, 0, api.rng(5), blocked)], "moon");
assert.equal(model.state("zzqqxx").next().share, 0);
console.log("Passed copy guard and unmatched prompt checks.");
