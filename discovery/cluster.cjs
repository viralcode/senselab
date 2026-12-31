const fs = require("fs"),
  communities = require("./group.js");
for (const model of [
  "lexical",
  "isolated",
  "connected",
  "cut",
  "hybrid",
  "auto_lexical",
  "auto_isolated",
  "auto_connected",
  "auto_hybrid",
]) {
  const pairs = new Float32Array(
      fs.readFileSync("work/" + model + ".knn").buffer,
    ),
    n = pairs.length / 30;
  const edges = [];
  for (let i = 0; i < n; i++)
    for (let k = 0; k < 15; k++) {
      let z = 30 * i + 2 * k;
      edges.push([i, pairs[z], pairs[z + 1]]);
    }
  const assignments = communities(edges, n);
  console.log(model, n, new Set(assignments).size);
  fs.writeFileSync("work/" + model + ".groups", JSON.stringify(assignments));
}
