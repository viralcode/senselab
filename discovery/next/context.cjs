const fs = require("fs"),
  cx = require("../features.js");
const key = process.argv[2];
if (!["new", "domain"].includes(key)) throw Error("Expected new or domain.");
const texts = JSON.parse(fs.readFileSync("work/" + key + ".json", "utf8"));
const rows = cx.scale(
  texts.map(cx.features),
  new Float32Array(fs.readFileSync("work/idf").buffer),
);
const I = new Uint16Array(rows.length * cx.limit),
  V = new Float32Array(I.length);
rows.forEach((r, i) =>
  r.forEach(([id, v], j) => {
    I[i * cx.limit + j] = id;
    V[i * cx.limit + j] = v;
  }),
);
const { index, score } = cx.lexical(rows);
for (let [k, v] of Object.entries({ I, V, index, score }))
  fs.writeFileSync("work/" + key + k, Buffer.from(v.buffer));
