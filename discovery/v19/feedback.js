const fs = require("fs"),
  dir = __dirname + "/../work/v19/";
const model = require("./discover.js")(
  require("./guide.json"),
  require("./grammar.js")(),
);
const out = require(dir + "feedback.json").map(([i, rows, guided]) => [
  i,
  model.search(rows, guided),
]);
fs.writeFileSync(dir + "revised.json", JSON.stringify(out));
