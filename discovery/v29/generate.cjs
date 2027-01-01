const { model, prompts, width } = JSON.parse(
  require("node:fs").readFileSync(0, "utf8"),
);
const writer = require("./writer.js")(model),
  revisions = require("./revisions.js");
function candidates(q) {
  const greedy = writer.decode(q)[0]?.code || "";
  const beam = writer
    .decode(q, 4)
    .map((r) => r.code)
    .filter((c) => c !== greedy);
  const edits = greedy
    ? revisions(greedy).filter((c) => !beam.includes(c))
    : [];
  return { greedy, beam, edits };
}
const drafts = prompts.map((q) =>
  width === 0 ? candidates(q) : writer.decode(q, width),
);
process.stdout.write(JSON.stringify(drafts));
