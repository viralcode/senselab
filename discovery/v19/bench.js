const fs = require("fs"),
  dir = __dirname + "/../work/v19/";
const g = require("./grammar.js")(),
  model = require("./discover.js")(require("./guide.json"), g);
const results = [];
for (const { group, name, examples, test } of require(dir + "challenge.json")) {
  for (const guided of [true, false]) {
    const found = model.search(examples, guided, true);
    const hits = found.run
      ? test.filter(([xs, y]) => found.run(xs) === y).length
      : 0;
    const row = {
      name,
      group,
      guided,
      hits,
      n: test.length,
      examples,
      ...found,
    };
    console.log(
      name,
      guided,
      hits,
      found.rank,
      found.matches,
      found.source?.split("\n").filter((x) => x.includes("        s = "))[0],
    );
    results.push(row);
  }
}
fs.writeFileSync(dir + "raw.json", JSON.stringify(results));
