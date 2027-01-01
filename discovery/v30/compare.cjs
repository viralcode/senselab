const fs = require("node:fs");
const { meta, prompts } = JSON.parse(fs.readFileSync(0, "utf8"));
const old = require("../v29/writer.js")(meta);
const net = require("./writer.js")(meta);
const { firstDraft } = require("./compose.js");
const lessons = require("./fit.cjs")(net);
const rows = prompts.map((q) => {
  const before = old.decode(q)[0];
  const after = firstDraft(net, q);
  const taught = firstDraft(net, q, lessons);
  return {
    q,
    taught: taught?.code || "",
    before: before?.code || "",
    after: after?.code || "",
    steps: after?.steps || 0,
  };
});
console.log(JSON.stringify(rows));
