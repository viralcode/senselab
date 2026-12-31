"use strict";
const W = require("./worlds.js"),
  L = require("./learning.js"),
  R = require("./research.js");
const fs = require("node:fs"),
  path = require("node:path");
const { split } = require("./benchmark.js");
const write = (file, x) =>
  fs.writeFileSync(
    path.join(__dirname, file),
    JSON.stringify(x, null, 2) + "\n",
  );
function train() {
  const weights = [1, 0.5, 1, 0.5, 0.25],
    rng = W.rng(718);
  // On training worlds only, branch six copies of the same model. Score the
  // post-intervention predictors on an independent panel from the simulator.
  let groups = 0,
    sumBest = 0;
  for (let seed = 1000; seed < 1048; seed++) {
    for (let world of W.shuffle([0, 1, 2, 3, 4, 5, 6], rng)) {
      const model = new L.Brain(seed);
      const { pool, pairs } = split(seed);
      let opts = W.shuffle(pool, rng);
      for (let t = 0; t < 24; t++) {
        if (t % 2 === 0) {
          const choices = R.candidates(model, W.shuffle(opts, rng).slice(0, 6));
          const xs = pairs.flat().slice(0, 8);
          const truth = xs.map((x) => W.oracle(world, seed, x, t));
          const loss = (m) =>
            xs.reduce((a, x, i) => a + (m.predict(x).p - truth[i]) ** 2, 0) /
            xs.length;
          const before = loss(model);
          const rewards = choices.map((c) => {
            const copy = Object.assign(new L.Brain(1), structuredClone(model));
            copy.learn(W.observe(world, seed, c.x, t));
            return before - loss(copy);
          });
          const mu = rewards.reduce((a, b) => a + b) / 6;
          const sd = Math.sqrt(
            rewards.reduce((s, v) => s + (v - mu) ** 2, 0) / 6,
          );
          const advantages = rewards.map((y) => (y - mu) / (sd + 0.002));
          const scores = choices.map((c) =>
            Math.exp(weights.reduce((s, w, i) => s + w * c.input[i], 0)),
          );
          const denom = scores.reduce((a, b) => a + b);
          const expected = advantages.reduce(
            (s, v, i) => s + (v * scores[i]) / denom,
            0,
          );
          // Gradient ascent on the exact six-way expected relative reward.
          for (let i = 0; i < weights.length; i++) {
            const grad = choices.reduce(
              (s, c, k) =>
                s +
                (scores[k] / denom) * (advantages[k] - expected) * c.input[i],
              0,
            );
            weights[i] = Math.max(
              -6,
              Math.min(6, weights[i] + 0.05 * (grad - 0.002 * weights[i])),
            );
          }
          groups++;
          sumBest += Math.max(...rewards);
        }
        const x = t % 2 ? opts[0] : R.propose(model, opts, weights).x;
        opts.splice(opts.indexOf(x), 1);
        model.learn(W.observe(world, seed, x, t));
      }
    }
  }
  return {
    weights,
    groups,
    branches: groups * 6,
    meanBestGain: sumBest / groups,
  };
}
function evaluate(policy) {
  const results = [];
  for (let seed = 500; seed < 530; seed++)
    for (let world = 0; world < 7; world++) {
      for (let method of ["random", "curious", "learned"]) {
        const rng = W.rng(Math.imul(seed + 80, 84801));
        const g = new R.Guard(Math.imul(seed + 151, 857));
        const { pairs, pool } = split(seed);
        let opts;
        for (let t = 0; t < 72; t++) {
          if (t % 24 === 0) opts = W.shuffle(pool, rng);
          const x =
            method === "random"
              ? opts[0]
              : method === "curious"
                ? g.full.suggest(opts).x
                : R.propose(g.full, opts, policy.weights).x;
          opts.splice(opts.indexOf(x), 1);
          g.learn(W.observe(world, seed, x, t));
        }
        let sums = Array(5).fill(0),
          hits = Array(5).fill(0);
        for (let x of pairs.flat()) {
          const y = W.oracle(world, seed, x, 71),
            r = g.predict(x);
          [
            ...r.probs,
            r.p,
            (r.w[0] * r.probs[0] + r.w[1] * r.probs[1]) / (r.w[0] + r.w[1]),
          ].forEach((p, i) => {
            sums[i] += (p - y) ** 2 / 24;
            hits[i] += (p >= 0.5 === !!y) / 24;
          });
        }
        results.push({ seed, world, method, sums, hits, weights: g.weights() });
      }
    }
  const summary = {
    order: ["single", "nogrow", "full", "guard", "guard_no_growth"],
  };
  for (let method of ["random", "curious", "learned"]) {
    const a = results.filter((d) => d.method === method);
    const mean = (k) =>
      a[0][k].map((_, j) => a.reduce((s, d) => s + d[k][j], 0) / a.length);
    summary[method] = {
      brier: mean("sums"),
      accuracy: mean("hits"),
      share: mean("weights"),
    };
  }
  write("../work/policy-runs.json", results);
  return summary;
}
if (require.main === module) {
  fs.mkdirSync(path.join(__dirname, "../work"), { recursive: true });
  const p = train();
  write("policy.json", p);
  console.log(p);
  const e = evaluate(p);
  write("fresh.json", e);
  console.log(e);
}
