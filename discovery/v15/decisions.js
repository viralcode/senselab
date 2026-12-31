"use strict";
// Exploratory follow-up. Score a single reader with different experiment selectors.
// Also score planning on matched starts using the same frozen predictor.
const W = require("./worlds.js"),
  L = require("./learning.js"),
  { split } = require("./benchmark.js");
const fs = require("node:fs"),
  path = require("node:path");
const totals = [];
for (let seed = 500; seed < 530; seed++) {
  const rows = [];
  for (let world = 0; world < 7; world++) {
    const { pairs, pool } = split(seed);
    const out = {};
    for (const selector of [
      "graph",
      "single",
      "rules",
      "uncertainty",
      "random",
    ]) {
      const rng = W.rng(Math.imul(seed + 80, 84801));
      const start = Math.imul(seed + 151, 857),
        single = new L.Brain(start, "single");
      const agent = selector === "graph" ? new L.Brain(start) : single;
      let opts;
      for (let t = 0; t < 72; t++) {
        if (t % 24 === 0) opts = W.shuffle(pool, rng);
        let x;
        if (selector === "graph" || selector === "single")
          x = agent.suggest(opts).x;
        else if (selector === "random") x = opts[0];
        else {
          const hypotheses = agent.hypotheses(),
            best = { score: -1 };
          for (let v of opts) {
            const p =
              selector === "rules"
                ? hypotheses.reduce(
                    (s, h) => s + h.weight * L.rules[h.i].y[v],
                    0,
                  )
                : agent.predict(v).p;
            const score = p * (1 - p);
            if (score > best.score) Object.assign(best, { score, x: v });
          }
          x = best.x;
        }
        opts.splice(opts.indexOf(x), 1);
        const r = W.observe(world, seed, x, t);
        single.learn(r);
        if (single !== agent) agent.learn(r);
      }
      const error = pairs
        .flat()
        .map((x) => (single.predict(x).p - W.oracle(world, seed, x, 71)) ** 2);
      out[selector] = error.reduce((s, v) => s + v / 24, 0);
      if (selector === "graph") {
        // Start in every withheld setting. Changing circuit switches at t=72.
        const neighbors = (x) => [
          x,
          ...Array.from({ length: 6 }, (_, i) => x ^ (1 << i)),
        ];
        const greedy = (x) =>
          neighbors(x).sort(
            (a, b) =>
              agent.predict(b).p -
              agent.predict(a).p -
              0.04 * ((b !== x) - (a !== x)),
          )[0];
        for (const x of pairs.flat()) {
          const utility = (a, b) =>
            W.oracle(world, seed, a, 72) +
            0.8 * W.oracle(world, seed, b, 73) -
            0.04 * ((x !== a) + 0.8 * (a !== b));
          const p = agent.plan(x),
            a = greedy(x);
          const scores = {
            planned: utility(p.x, p.y),
            greedy: utility(a, greedy(a)),
            uniform: 0,
          };
          for (const v of neighbors(x))
            for (const u of neighbors(v)) scores.uniform += utility(v, u) / 49;
          for (const [key, v] of Object.entries(scores))
            out[key] = (out[key] || 0) + v / 24;
        }
      }
    }
    rows.push(out);
  }
  totals.push(rows);
}
const rng = W.rng(3456);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
function stats(values) {
  const boot = Array.from({ length: 4000 }, () =>
    mean(values.map(() => values[Math.floor(rng() * values.length)])),
  ).sort((a, b) => a - b);
  return [mean(values), boot[100], boot[3899]];
}
const bySeed = (k) => totals.map((rows) => mean(rows.map((row) => row[k])));
const report = { means: {}, differences: {} };
for (const k of Object.keys(totals[0][0])) {
  report.means[k] = mean(bySeed(k));
  if (!["planned", "graph"].includes(k)) {
    const target = ["greedy", "uniform"].includes(k) ? "planned" : "graph";
    const ref = bySeed(k);
    report.differences[target + "_minus_" + k] = stats(
      bySeed(target).map((v, i) => v - ref[i]),
    );
  }
}
fs.writeFileSync(
  path.join(__dirname, "decisions.json"),
  JSON.stringify(report, null, 2) + "\n",
);
console.log(report);
