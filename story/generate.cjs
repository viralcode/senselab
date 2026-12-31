#!/usr/bin/env node
require("./weights.js");
require("./strength.js");
require("./lexicon.js");
const model = require("./engine.js")(
  globalThis.storyWeights,
  require("./route.js"),
);
const writer = require("./write.js")(model, globalThis.planStrength);
module.exports = { model, writer };
if (require.main === module) {
  const [prompt, ...args] = process.argv.slice(2);
  if (!prompt)
    throw Error("Give an English story opening as the first argument.");
  const opt = (k, d) =>
    args.includes(k) ? Number(args[args.indexOf(k) + 1]) : d;
  const seed = opt("--seed", 17),
    limit = opt("--limit", 112),
    temperature = opt("--temperature", 0.76),
    linked = !args.includes("--off");
  if (
    ![seed, limit, temperature].every(Number.isFinite) ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > 255 ||
    temperature < 0 ||
    temperature > 2
  )
    throw Error("Invalid generation options");
  const guard = !args.includes("--unfiltered");
  const out = [writer.run(prompt, { seed, limit, temperature, linked, guard })];
  if (args.includes("--review"))
    out.push(
      writer.run(prompt, { seed: seed + 1, limit, temperature, linked, guard }),
    );
  out.sort((a, b) => b.review.score - a.review.score);
  if (args.includes("--json")) console.log(JSON.stringify(out, null, 2));
  else console.log(out[0].opening + out[0].text);
}
