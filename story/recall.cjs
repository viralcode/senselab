const { model } = require("./generate.cjs"),
  assert = require("node:assert/strict"),
  fs = require("fs");
const data = require("./work/recall.json");
for (const row of data) {
  assert.deepEqual(model.encode(row.prompt), row.ids);
  const { shift } = model.plan(row.ids);
  row.linkedMargin =
    row.margin +
    globalThis.planStrength * (shift[row.tokens[0]] - shift[row.tokens[1]]);
  delete row.ids;
  delete row.tokens;
}
for (const gap of [0, 1]) {
  const rows = data.filter((r) => r.gap === gap);
  console.log({
    gap,
    count: rows.length,
    off: rows.filter((r) => r.margin > 0).length,
    linked: rows.filter((r) => r.linkedMargin > 0).length,
  });
}
fs.writeFileSync("recall.json", JSON.stringify(data, null, 2) + "\n");
