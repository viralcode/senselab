const fs = require("fs");
require("../encoder.js");
require("./pointers.js");
require("./refine.js");
require("./trust-weights.js");
const adapted = process.argv.includes("--adapted");
if (adapted) require("./adapted.js");
const pointers = require("./predict.js")(
  require("./input.js"),
  adapted ? adaptedWeights : spanWeights,
);
const make = (options) =>
  require("./model.js")(
    require("../runtime.js"),
    require("../features.js"),
    require("../group.js"),
    pointers,
    relationWeights,
    trustWeights,
    refineWeights,
    options,
  );
module.exports = { make, pointers };
if (require.main === module) {
  const model = make({ useRefiner: process.argv.includes("--refine") });
  const lines = fs
    .readFileSync(0, "utf8")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  const { records, decisions } = model.analyze(lines);
  console.log(
    JSON.stringify(
      {
        records: records.map(({ names, manual, alternatives, near }) => ({
          names,
          manual,
          alternatives: alternatives?.map((v) => v.names),
          nearest: near[0],
        })),
        decisions,
      },
      null,
      2,
    ),
  );
}
