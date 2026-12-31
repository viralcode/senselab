// Decode with the browser weights and compare a hash over all drafts with PyTorch.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const create = require("../v24/transformer.js");
const read = (file) =>
  JSON.parse(fs.readFileSync(path.join(__dirname, file), "utf8"));
const html = fs.readFileSync(process.argv[2], "utf8");
const payload = html.match(
  /<script type="application\/json" id="sl24">([\s\S]*?)<\/script>/,
);
if (!payload) throw Error("Missing Transformer");
const model = create(JSON.parse(payload[1]));
const expected = read("results.json").policy;
let count = 0;
for (const [name, suite] of Object.entries({
  direct: "eval",
  paraphrase: "paraphrase",
  transfer: "transfer",
})) {
  const tasks = read("../v24/adapted-" + suite + ".json").results;
  const drafts = tasks.map(({ prompt }) =>
    JSON.stringify(model.write(prompt).source),
  );
  const hash = crypto
    .createHash("sha256")
    .update("[" + drafts.join(", ") + "]")
    .digest("hex");
  if (hash !== expected[name].sha256)
    throw Error(name + " differs from Python");
  count += drafts.length;
}
if (count !== 180) throw Error("Incorrect number of prompts");
console.log("Browser weights matched PyTorch on", count, "prompts");
