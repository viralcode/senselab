// Compare the translator embedded in the actual release with Python evaluation traces.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const read = (name) =>
  JSON.parse(fs.readFileSync(path.join(__dirname, name), "utf8"));
const html = fs.readFileSync(process.argv[2], "utf8");
const worker = html
  .split('<script type="text/plain" id="workflowWorker">')[1]
  .split("</script>")[0];
const ctx = vm.createContext({ self: {} });
vm.runInContext(worker + "\nthis.parse=q=>instructions(q,translate);", ctx);
const rows = Object.values(read("results.json"))
  .flatMap((g) => g.rows || [])
  .concat(read("blind.json").v27.rows);
let passed = 0;
for (const row of rows) {
  let steps = [];
  try {
    steps = ctx.parse(row.prompt);
  } catch (e) {
    if (row.instructions.length) throw e;
  }
  assert.equal(
    JSON.stringify(steps),
    JSON.stringify(row.instructions),
    row.prompt,
  );
  passed++;
}
console.log("Identical English interpretations:", passed);
