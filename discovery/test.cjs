const assert = require("node:assert/strict"),
  fs = require("fs"),
  m = require("./run.cjs");
const ref = require("./reference.json"),
  text = require("./work/blind.json");
const { z, index } = m.vectors(m.features(text));
let err = 0;
for (let i = 0; i < ref.first.length; i++) {
  assert.deepEqual([...index.slice(i * 5, i * 5 + 5)], ref.neighbors[i]);
  ref.first[i].forEach((v, j) => (err = Math.max(err, Math.abs(v - z[i][j]))));
}
console.log("maximum encoder difference", err);
assert(err < 0.0001);
let wordErr = 0;
const words = require("./work/blind.tokens.json"),
  torch = new Float32Array(fs.readFileSync("work/predicted.logits").buffer);
for (let j = 0; j < 64; j++) {
  const y = m.logits(words[j]);
  y.forEach(
    (v, t) => (wordErr = Math.max(wordErr, Math.abs(v - torch[j * 180 + t]))),
  );
}
console.log("maximum tagger difference", wordErr);
assert(wordErr < 0.0001);
const demo = [
  "[Sol] daxes [Oro].",
  "[Pia] daxes [Ena].",
  "[Sol] velps [Oro].",
  "[Pia] velps [Ena].",
  "[Iva] daxes [Ion].",
  "[Ola] velps [Vue].",
  "[Toby] lives near [Rio].",
  "[Tess] lives near [Asia].",
];
const result = m.analyze(demo);
assert.equal(result.records[4].group, result.records[5].group);
assert.notEqual(result.records[4].group, result.records[6].group);
assert.throws(() => m.analyze(["[A] likes B", "x"]));
console.log("Passed repeated pairs, input validation and deployment parity.");
