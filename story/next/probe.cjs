const fs = require("fs"),
  assert = require("node:assert/strict");
require("./graph");
const e = require("./events"),
  memory = require("./binding")(e, eventWeights),
  refs = require("./parity.json");
let err = 0;
require("./examples.json").forEach(({ ns, os, trace }, i) => {
  let state = Array.from({ length: ns.length * os.length }, memory.empty);
  trace.forEach(([s], t) => {
    state = memory.step(state, e.describe(s, ns, os)).next;
    state.forEach((row, j) =>
      row.forEach(
        (a, k) => (err = Math.max(err, Math.abs(a - refs[i][t][j][k]))),
      ),
    );
  });
});
assert(err < 0.00001);
console.log("maximum graph error", err);
const rows = [];
function add(group, prompt, y) {
  const row = { group, prompt, y };
  for (let mode of ["linked", "isolated", "cut"]) {
    const a = memory.ask(prompt, mode);
    assert(a, prompt);
    row[mode] = a.answer;
  }
  rows.push(row);
}
for (let r of require("../recall.json")) add("original", r.prompt, r.correct);
const people = [
  "Kira",
  "Drew",
  "Imani",
  "Ravi",
  "Nia",
  "Jo",
  "Sofia",
  "Leo",
  "Amal",
  "Pia",
  "Chen",
  "Omar",
];
const objects = [
  "ball",
  "scooter",
  "mug",
  "lamp",
  "watch",
  "suitcase",
  "violin",
  "towel",
  "camera",
  "tent",
  "crayon",
  "pillow",
];
const palette = [
  "purple",
  "silver",
  "orange",
  "teal",
  "red",
  "turquoise",
  "gold",
  "yellow",
  "gray",
  "green",
  "blue",
  "violet",
];
let seed = 113;
const pick = (a) => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return a[Math.floor((seed / 4294967296) * a.length)];
};
const select = (a, n) => {
  const s = new Set();
  while (s.size < n) s.add(pick(a));
  return [...s];
};
for (let i = 0; i < 320; i++) {
  const [a, b, c, d] = select(people, 4),
    [o, m] = select(objects, 2),
    [x, y, z] = select(palette, 3);
  const pre = `${a} had a ${x} ${o}. ${a} had a ${y} ${m}. ${b} had a ${z} ${o}.`;
  const q = (person, obj = o) => `What color is ${person}'s ${obj}?`;
  const hop = `${a} gave the ${o} to ${c}.`;
  const distract = `The sky was ${y}. ${c} looked at a ${z} ${o}.`;
  add("multiple", pre + " " + q(a, i % 2 ? m : o), i % 2 ? y : x);
  add("distraction", pre + " " + (distract + " ").repeat(12) + q(a), x);
  add("update", pre + ` ${a} painted the ${o} ${y}. ${distract} ${q(a)}`, y);
  add("transfer", pre + " " + hop + " " + q(c), x);
  add(
    "chain",
    pre +
      ` ${hop} ${distract} ${d} received the ${o} from ${c}. ${d} handed ${b} the ${o}. ${q(b)}`,
    x,
  );
  add("former", pre + " " + hop + " " + q(a), null);
  add("unseen", pre + " " + q(d), null);
  add(
    "negated",
    pre +
      ` ${a} almost gave the ${o} to ${c}. ${a} never had a ${y} ${o}. ${q(a)}`,
    x,
  );
  // Test paraphrases with verbs entirely absent from the training stories.
  add(
    "new_verbs",
    pre +
      " " +
      pick([
        `${a} donated the ${o} to ${c}.`,
        `${a} gifted ${c} the ${o}.`,
        `${c} inherited the ${o} from ${a}.`,
        `${a} let ${c} keep the ${o}.`,
      ]) +
      " " +
      q(c),
    x,
  );
  add(
    "hypothetical",
    pre +
      " " +
      pick([
        `If ${a} gave the ${o} to ${c}, that would be nice.`,
        `${a} might have given the ${o} to ${c}.`,
        `${a} could have painted the ${o} ${z}.`,
        `${a} wished the ${o} was ${z}.`,
      ]) +
      " " +
      q(a),
    x,
  );
}
const stats = {};
for (const row of rows) {
  let s = (stats[row.group] ??= {
    n: 0,
    linked: 0,
    isolated: 0,
    cut: 0,
    abstain: 0,
  });
  s.n++;
  for (let m of ["linked", "isolated", "cut"]) s[m] += Number(row.y === row[m]);
  s.abstain += Number(row.linked === null);
}
console.table(stats);
fs.writeFileSync("probe.json", JSON.stringify(stats, null, 2) + "\n");
fs.writeFileSync("work/probe.json", JSON.stringify(rows, null, 2));
