#!/usr/bin/env node
require("../weights");
require("../lexicon");
require("../strength");
require("./refit");
require("./merges");
require("./graph");
const memory = require("./binding")(
  require("./events"),
  globalThis.eventWeights,
);
Object.assign(globalThis.storyWeights.decoder, globalThis.refitWeights);
const decoder = require("../engine")(
  globalThis.storyWeights,
  require("../route"),
);
const model = require("./upgrade")(
  decoder,
  globalThis.storyWeights,
  globalThis.extraMerges,
  memory,
);
const writer = require("../write")(model, globalThis.planStrength);
module.exports = { model, writer, memory };
if (require.main === module) {
  const [prompt, ...args] = process.argv.slice(2);
  if (!prompt) throw Error("Provide the opening in quotes");
  if (args.includes("--ask"))
    console.log(JSON.stringify(memory.ask(prompt), null, 2));
  else {
    const opt = (k, d) =>
      args.includes(k) ? Number(args[args.indexOf(k) + 1]) : d;
    const o = {
      linked: !args.includes("--no-topics"),
      facts: !args.includes("--no-facts"),
      seed: opt("--seed", 17),
      temperature: opt("--temperature", 0.76),
      limit: opt("--limit", 112),
    };
    if (
      ![o.seed, o.temperature, o.limit].every(Number.isFinite) ||
      o.limit < 1 ||
      o.limit > 255 ||
      !Number.isInteger(o.limit) ||
      o.temperature < 0 ||
      o.temperature > 2
    )
      throw Error("Invalid generation options.");
    const outputs = [writer.run(prompt, o)];
    if (args.includes("--review"))
      outputs.push(writer.run(prompt, { ...o, seed: o.seed + 1 }));
    outputs.sort((a, b) => b.review.score - a.review.score);
    console.log(
      args.includes("--json")
        ? JSON.stringify(outputs, null, 2)
        : prompt + outputs[0].text,
    );
  }
}
