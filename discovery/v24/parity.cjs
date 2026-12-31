// Check the exact inference weights from the HTML against offline PyTorch predictions.
const fs = require("node:fs");
const path = require("node:path");
const create = require("./transformer.js");
const file = fs.readFileSync(process.argv[2], "utf8");
const payload = file.match(
  /<script type="application\/json" id="sl24">([\s\S]*?)<\/script>/,
);
if (!payload) throw Error("Missing Transformer");
const model = create(JSON.parse(payload[1]));
let count = 0,
  differences = [];
for (const test of ["eval", "paraphrase", "transfer"]) {
  const { results } = JSON.parse(
    fs.readFileSync(path.join(__dirname, "adapted-" + test + ".json"), "utf8"),
  );
  for (const { prompt, code } of results) {
    const output = model.write(prompt).source;
    if (code !== output) differences.push({ prompt, code, output });
    count++;
  }
}
console.log({ count, differences: differences.length });
if (differences.length || count !== 180)
  throw Error(JSON.stringify(differences.slice(0, 3)));
