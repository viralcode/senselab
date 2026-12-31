const fs = require("fs");
const report = {};
for (const v of ["v18", "v19"]) {
  const model = require("../" + v + "/engine.js")({
    decoder: require("../v18/decoder.json"),
    digits: require("../v18/digits.json"),
    routes: require("../" + v + "/routes.json"),
  });
  report[v] = {};
  for (const file of [
    "../v18/questions",
    "../v18/fresh",
    "./development",
    "./final",
  ]) {
    if (!fs.existsSync(__dirname + "/" + file + ".json")) continue;
    const rows = require(file + ".json");
    let s = {};
    for (const [q, goal, domain] of rows) {
      const mode = domain || (Array.isArray(goal) ? "code" : "math");
      const group = goal === null ? "ambiguous" : mode;
      const r = (s[group] ??= {
        correct: 0,
        wrong: 0,
        declined: 0,
        results: [],
      });
      let got = null;
      try {
        got =
          mode === "math"
            ? model.math(q).answer
            : model.code(q).plans.map((p) => p.lesson.key);
      } catch (e) {
        if (e.name !== "Error") throw e;
      }
      const ok = JSON.stringify(got) === JSON.stringify(goal);
      r[ok ? "correct" : got === null ? "declined" : "wrong"]++;
      r.results.push({ q, goal, got });
      if (!ok) console.log(q, got);
    }
    report[v][file] = s;
    console.log(
      v,
      file,
      Object.entries(s).map(([k, r]) => [k, r.correct, r.wrong, r.declined]),
    );
  }
}
fs.writeFileSync(
  __dirname + "/language_report.json",
  JSON.stringify(report, null, 2) + "\n",
);
