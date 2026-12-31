const { model: m, writer: w } = require("./generate.cjs");
const fs = require("fs"),
  assert = require("node:assert/strict");
const rows = require("../recall.json");
const extra = [];
for (let i = 0; i < 32; i++) {
  const a = ["Ava", "Eli", "Mei", "Kai"][i % 4],
    b = ["Jaya", "Leo", "Arlo", "Tara"][i % 4],
    c = ["Eve", "Will", "Noah", "Liv"][i % 4],
    obj = ["book", "car", "ball", "coat"][Math.floor(i / 4) % 4];
  const [x, y] = i < 16 ? ["red", "blue"] : ["blue", "red"];
  extra.push({
    prompt: `${a} had a ${x} ${obj}. ${c} had a ${y} ${obj}. ${a} gave the ${obj} to ${b}. ${b} handed ${c} the ${obj}. ${c}'s ${obj} was`,
    correct: x,
    foil: y,
    gap: 2,
  });
}
const all = [];
for (const { prompt, correct, foil, linkedMargin, gap } of [
  ...rows,
  ...extra,
]) {
  const ids = m.encode(prompt),
    pl = m.plan(ids),
    feed = m.decoder();
  let x;
  for (let j = 0; j < ids.length; j++) x = feed(ids[j], j === ids.length - 1);
  for (let j = 0; j < x.length; j++)
    x[j] += pl.shift[j] * globalThis.planStrength;
  const y = m.parts.indexOf(" " + correct),
    z = m.parts.indexOf(" " + foil);
  assert(y > 0 && z > 0);
  const choice = x[y] > x[z],
    base = m.parts[x.indexOf(Math.max(...x))];
  const r = m.intervention(prompt);
  r.adjust(x, "");
  const after = m.parts[x.indexOf(Math.max(...x))];
  const result = {
    prompt,
    correct,
    foil,
    gap,
    oldPair: linkedMargin === undefined ? null : linkedMargin > 0,
    plainPair: choice,
    readPair: x[y] > x[z],
    plainTop: base.trim(),
    readTop: after.trim(),
    before: r.events[0]?.before,
    after: r.events[0]?.after,
  };
  all.push(result);
  if (all.length % 32 === 0) console.log("scored", all.length);
}
const summary = {};
for (let group of [0, 1, 2]) {
  let a = all.filter((x) => x.gap === group);
  const hits = (k) =>
    a.filter((x) => x[k] === true || x[k] === x.correct).length;
  summary[group] = {
    n: a.length,
    oldPair: group === 2 ? null : hits("oldPair"),
    plainPair: hits("plainPair"),
    readPair: hits("readPair"),
    plainTop: hits("plainTop"),
    readTop: hits("readTop"),
  };
}
console.log(summary);
fs.writeFileSync(
  "choices.json",
  JSON.stringify({ summary, all }, null, 2) + "\n",
);
