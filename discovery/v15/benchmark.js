"use strict";
const L = require("./learning.js"),
  W = require("./worlds.js"),
  fs = require("node:fs"),
  path = require("node:path");
const out = path.join(__dirname, "../work");
fs.mkdirSync(out, { recursive: true });
function baseline(mode) {
  const data = [],
    w = Array(22).fill(0);
  const predict = (x) => {
    if (mode === "nearest") {
      let d = 7,
        s = 0,
        n = 0;
      for (const r of data) {
        const k = Wdistance(x, r.x);
        if (k > d) continue;
        if (k < d) {
          d = k;
          s = n = 0;
        }
        n += r.trust;
        s += r.y * r.trust;
      }
      return (0.5 + s) / (1 + n);
    }
    return (
      1 / (1 + Math.exp(-w.reduce((v, t, j) => v + t * L.features[x][j], 0)))
    );
  };
  const Wdistance = (x, y) => L.distance[x][y];
  return {
    predict: (x) => ({ p: predict(x) }),
    learn: (r) => {
      const p = predict(r.x);
      if (mode === "logistic")
        for (let j = 0; j < w.length; j++)
          w[j] -= 0.18 * (p - r.y) * (2 * r.trust - 1) * L.features[r.x][j];
      data.push(r);
    },
  };
}
function split(seed) {
  const rng = W.rng(Math.imul(seed + 37, 9371)),
    axis = seed % 6;
  const left = W.shuffle(
    W.all.filter((x) => !(x & (1 << axis))),
    rng,
  );
  const pairs = left.slice(0, 12).map((x) => [x, x ^ (1 << axis)]);
  return { pairs, pool: W.all.filter((i) => !pairs.flat().includes(i)) };
}
const modes = [
  "nearest",
  "logistic",
  "single",
  "fixed",
  "nogrow",
  "isolated",
  "stop",
  "full",
];
function run(world, seed, policy) {
  const { pairs, pool } = split(seed);
  const start = Math.imul(seed + 151, 857);
  const models = Object.fromEntries(
    modes.map((m) => [
      m,
      ["logistic", "nearest"].includes(m) ? baseline(m) : new L.Brain(start, m),
    ]),
  );
  const agent = models.full,
    rng = W.rng(Math.imul(seed + 80, 84801));
  const log = [],
    tests = [];
  let options;
  for (let time = 0; time < 72; time++) {
    if (time % 24 === 0) options = W.shuffle(pool, rng);
    const x = policy === "active" ? agent.suggest(options).x : options[0];
    options.splice(options.indexOf(x), 1);
    const r = W.observe(world, seed, x, time);
    for (let m of Object.values(models)) m.learn(r);
    log.push([x, r.y, r.trust]);
    if ([8, 16, 24, 32, 48, 56, 72].includes(time + 1)) {
      const xs = pairs.flat(),
        truth = xs.map((i) => W.oracle(world, seed, i, time));
      const predictions = Object.fromEntries(
        modes.map((k) => [k, xs.map((i) => models[k].predict(i).p)]),
      );
      tests.push({
        n: time + 1,
        truth,
        predictions,
        experts: agent.nodes.length,
      });
    }
  }
  return {
    world,
    seed,
    policy,
    log,
    xs: pairs.flat(),
    tests,
    events: agent.events,
    counts: Object.fromEntries(
      ["full", "isolated", "stop"].map((k) => [k, models[k].nodes.length]),
    ),
  };
}
if (require.main === module) {
  const seeds = Number(process.argv[2] || 30),
    file = path.join(out, "v15.jsonl");
  fs.writeFileSync(file, "");
  for (let i = 0; i < seeds; i++) {
    for (let w = 0; w < W.meta.length; w++)
      for (let p of ["active", "random"])
        fs.appendFileSync(file, JSON.stringify(run(w, 200 + i, p)) + "\n");
    if (i % 5 === 4) console.log(i + 1, "seeds");
  }
}
module.exports = { split, run };
