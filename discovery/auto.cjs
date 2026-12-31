const fs = require("fs"),
  select = require("./select.js"),
  { features, scale, lexical, limit } = require("./features.js");
const rows = require("./work/blind.tokens.json"),
  out = new Float32Array(fs.readFileSync("work/predicted.logits").buffer);
const guesses = rows.map((words, i) =>
  select(words, out.subarray(i * 180, i * 180 + words.length * 5)),
);
fs.writeFileSync("work/auto.json", JSON.stringify(guesses.map((v) => v.text)));
fs.writeFileSync(
  "work/pairs.json",
  JSON.stringify(guesses.map((v) => v.spans)),
);
const idf = new Float32Array(fs.readFileSync("work/idf").buffer),
  reps = scale(
    guesses.map((v) => features(v.text)),
    idf,
  );
const I = new Uint16Array(reps.length * limit),
  V = new Float32Array(I.length);
reps.forEach((r, i) =>
  r.forEach(([id, w], k) => {
    I[i * limit + k] = id;
    V[i * limit + k] = w;
  }),
);
const { index, score } = lexical(reps);
for (let [key, data] of Object.entries({ I, V, index, score }))
  fs.writeFileSync("work/auto" + key, Buffer.from(data.buffer));
