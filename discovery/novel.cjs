const model = require("./run.cjs");
const fs = require("fs");
let seed = 151;
function word() {
  let s = "";
  for (let i = 0; i < 8; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    s += String.fromCharCode(97 + Math.floor((seed / 4294967296) * 26));
  }
  return s;
}
const rows = [];
for (let i = 0; i < 100; i++) {
  const verbs = Array.from({ length: 8 }, word);
  for (let regime of [
    "no fitting",
    "one shared pair",
    "two shared pairs",
    "misleading pairs",
    "combined mode",
  ]) {
    const lines = [];
    for (let j = 0; j < 8; j++) {
      const other =
        regime === "misleading pairs" && j >= 4 ? (j + 1) % 4 : j % 4;
      const third = regime === "one shared pair" ? j : other;
      lines.push(
        "[Q" + other + "] " + verbs[j] + " [R" + other + "].",
        "[A" + third + "] " + verbs[j] + " [B" + third + "].",
        "[C" + j + "] " + verbs[j] + " [D" + j + "].",
      );
    }
    const { records } = model.analyze(lines, {
      repeat: regime !== "no fitting",
      mode: regime === "combined mode" ? "hybrid" : "connected",
    });
    let matches = 0,
      errors = 0;
    for (let j = 0; j < 4; j++)
      for (let k = 0; k < 4; k++)
        if (records[j * 3 + 2].group === records[(k + 4) * 3 + 2].group) {
          if (j === k) matches++;
          else errors++;
        }
    rows.push({ regime, matches, errors });
  }
}
const summary = {};
for (let { regime, matches, errors } of rows) {
  const v = (summary[regime] ??= { trials: 0, joined: 0, falseJoins: 0 });
  v.trials++;
  v.joined += matches;
  v.falseJoins += errors;
}
console.table(summary);
fs.writeFileSync("novel.json", JSON.stringify(summary, null, 2) + "\n");
