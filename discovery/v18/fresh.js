const fs = require("fs"),
  load = (k) => JSON.parse(fs.readFileSync(__dirname + "/" + k + ".json"));
const model = require("./engine.js")({
  routes: load("routes"),
  digits: load("digits"),
  decoder: load("decoder"),
});
let report = {};
for (const [text, target] of load("fresh")) {
  const code = Array.isArray(target),
    kind = code ? "code" : "math";
  const r = (report[kind] ??= {
    correct: 0,
    wrong: 0,
    abstain: 0,
    results: [],
  });
  let out = null;
  try {
    out = code
      ? model.code(text).plans.map((p) => p.lesson.key)
      : model.math(text).answer;
  } catch (e) {
    if (e.name !== "Error") throw e;
  }
  const result =
    out === null
      ? "abstain"
      : JSON.stringify(out) === JSON.stringify(target)
        ? "correct"
        : "wrong";
  r[result]++;
  r.results.push({ text, target, out });
  if (result !== "correct") console.log(text, out);
}
fs.writeFileSync(
  __dirname + "/fresh_results.json",
  JSON.stringify(report, null, 2),
);
console.log(Object.values(report).map((r) => [r.correct, r.wrong, r.abstain]));
