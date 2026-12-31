const fs = require("fs");
require("./finder.js");
require("./encoder.js");
const model = require("./runtime.js")(
  require("./features.js"),
  require("./mention.js"),
  require("./select.js"),
  require("./group.js"),
  globalThis.relationWeights,
  globalThis.mentionWeights,
);
module.exports = model;
if (require.main === module) {
  const lines = fs
    .readFileSync(0, "utf8")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  const { groups } = model.analyze(lines, {
    mode: process.argv.includes("--hybrid") ? "hybrid" : "connected",
    repeat: !process.argv.includes("--no-pairs"),
  });
  for (const [i, g] of groups.entries()) {
    console.log("Group", i + 1);
    for (const r of g)
      console.log(" ", r.names[0], "→", r.names[1], " | ", r.line);
  }
}
