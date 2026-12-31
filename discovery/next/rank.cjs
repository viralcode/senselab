const fs = require("fs"),
  cx = require("../features.js");
require("./pointers.js");
const m = require("./predict.js")(require("./input.js"), spanWeights);
const data = require("../work/blind.tokens.json");
const answers = data.map((r) => m.rank(r));
fs.writeFileSync(
  "work/ranks.json",
  JSON.stringify(answers.map((v) => v.map((q) => [q.spans, q.score]))),
);
fs.writeFileSync(
  "work/parity.json",
  JSON.stringify(data.slice(0, 20).map((r) => m.encode(r).map((x) => [...x]))),
);
fs.writeFileSync(
  "work/new.json",
  JSON.stringify(answers.map((v) => v[0].text)),
);
require("child_process").execFileSync(process.execPath, [
  "next/context.cjs",
  "new",
]);
