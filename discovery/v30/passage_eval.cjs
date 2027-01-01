const { model, data, calibrate } = JSON.parse(
  require("node:fs").readFileSync(0, "utf8"),
);
const net = require("./writer")(model);
const head = net.dialogue();
const notes = require("./chat_tools").chatReading;
const make = require("./conversation");
const answers = data.map(([paragraph, q]) => {
  const r = notes();
  r.add(paragraph);
  const line = r.read(q, false);
  const short = line ? head.readSpan(q, line) : null;
  const match = head.passage.extract(q, r.lines(), calibrate ? 2.4 : undefined);
  const passage = match?.span;
  if (calibrate) return { passage, score: match?.score ?? null };
  // Only score verbatim spans here, excluding quotes and other routes.
  // Keep the Python writer disconnected on this QA-only run.
  const chat = make(net, () => null);
  chat.ask("Notes: " + paragraph);
  const result = chat.ask(q);
  return {
    short: short || null,
    passage: passage || null,
    chat: result.span || null,
  };
});
process.stdout.write(JSON.stringify(answers));
