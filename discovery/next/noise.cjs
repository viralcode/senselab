// Test update permissions separately from similarity-based grouping.
const legacy = require("../run.cjs"),
  fresh = require("./run.cjs").make();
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
const totals = {};
for (let trial = 0; trial < 100; trial++) {
  const verbs = Array.from({ length: 8 }, word);
  for (let [name, clean, wrong] of [
    ["clean2", 2, 0],
    ["wrong2", 0, 2],
    ["clean4", 4, 0],
    ["mixed", 5, 2],
    ["tied", 3, 3],
    ["wrong4", 0, 4],
  ]) {
    const lines = [],
      probe = [];
    for (let j = 0; j < 8; j++) {
      for (let m = 0; m < clean + wrong; m++) {
        const i = (j + (j >= 4 && m >= clean ? 1 : 0)) % 4;
        lines.push(
          "[X" + m + "-" + i + "] " + verbs[j] + " [Y" + m + "-" + i + "].",
        );
      }
      probe.push(lines.length);
      lines.push("[A" + j + "] " + verbs[j] + " [B" + j + "].");
    }
    for (const [tag, model] of [
      ["old", legacy],
      ["new", fresh],
    ]) {
      const { records, decisions } = model.analyze(lines);
      const total = (totals[name + "_" + tag] ??= {
        correctUpdates: 0,
        falseUpdates: 0,
        sameGroupTrue: 0,
        sameGroupFalse: 0,
      });
      for (let j = 0; j < 4; j++)
        for (let k = 0; k < 4; k++) {
          const a = records[probe[j]],
            b = records[probe[4 + k]];
          const active =
            tag === "old"
              ? (j === k ? clean : 0) + (j === (k + 1) % 4 ? wrong : 0) >= 2
              : decisions.some(
                  (v) =>
                    !v.reason &&
                    [v.a, v.b].includes(a.key) &&
                    [v.a, v.b].includes(b.key),
                );
          if (active) total[j === k ? "correctUpdates" : "falseUpdates"]++;
          if (a.group === b.group)
            total[j === k ? "sameGroupTrue" : "sameGroupFalse"]++;
        }
    }
  }
}
console.table(totals);
fs.writeFileSync("next/noise.json", JSON.stringify(totals, null, 2) + "\n");
