const fs = require("fs"),
  { features, fit, scale, lexical, limit } = require("./features.js");
function save(name, t) {
  fs.writeFileSync("work/" + name, Buffer.from(t.buffer));
}
let idf;
for (const split of ["learn", "blind"]) {
  const inputs = require("./work/" + split + ".json"),
    rows = inputs.map(features);
  if (split === "learn") {
    idf = fit(rows);
    save("idf", idf);
  }
  const normalized = scale(rows, idf);
  const I = new Uint16Array(inputs.length * limit),
    V = new Float32Array(I.length);
  normalized.forEach((r, i) =>
    r.forEach(([id, w], k) => {
      I[i * limit + k] = id;
      V[i * limit + k] = w;
    }),
  );
  const { index, score } = lexical(normalized);
  for (let [key, data] of Object.entries({ I, V, index, score }))
    save(split + key, data);
  console.log(
    split,
    inputs.length,
    "nearest overlap",
    score.reduce((s, v, i) => s + (i % 5 ? 0 : v), 0) / inputs.length,
  );
}
