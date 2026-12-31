"use strict";
const Research = (() => {
  const L = typeof module !== "undefined" ? require("./learning.js") : Learning;
  function candidates(full, pool) {
    const hyps = full.hypotheses();
    const freq = Array(64).fill(0);
    for (const r of full.log.slice(-48)) freq[r.x]++;
    const recent = full.log.slice(-12);
    return pool.map((x) => {
      const { p, fs } = full.predict(x);
      const prior = hyps.reduce((s, h) => s + h.weight * L.rules[h.i].y[x], 0);
      const spread = fs.reduce(
        (s, f) => s + f.a * (1 / (1 + Math.exp(-f.l)) - p) ** 2,
        0,
      );
      const nearest = recent.length
        ? Math.min(...recent.map((t) => L.distance[x][t.x]))
        : 6;
      return {
        x,
        p,
        input: [
          4 * prior * (1 - prior),
          4 * p * (1 - p),
          4 * spread,
          1 / (1 + freq[x]),
          nearest / 6,
        ],
      };
    });
  }
  function propose(full, pool, weights) {
    const choices = candidates(full, pool);
    for (let c of choices)
      c.value = c.input.reduce((s, v, i) => s + v * weights[i], 0);
    return choices.sort((a, b) => b.value - a.value)[0];
  }
  // A second, independent experiment. Allocate forecast weight by losses observed before updates.
  class Guard {
    constructor(seed) {
      this.models = [
        new L.Brain(seed, "single"),
        new L.Brain(seed, "nogrow"),
        new L.Brain(seed, "full"),
      ];
      this.logits = [0, -1, -2];
    }
    get full() {
      return this.models[2];
    }
    weights() {
      const mx = Math.max(...this.logits),
        e = this.logits.map((v) => Math.exp(v - mx));
      return e.map((v) => v / e.reduce((a, b) => a + b));
    }
    predict(x) {
      const w = this.weights(),
        probs = this.models.map((m) => m.predict(x).p);
      return { p: probs.reduce((s, p, i) => s + p * w[i], 0), probs, w };
    }
    learn(r) {
      const before = this.predict(r.x);
      this.models.forEach((m, i) => {
        this.logits[i] =
          0.985 * this.logits[i] - 1.4 * L.loss(before.probs[i], r);
        m.learn(r);
      });
      return before;
    }
    static restore(data) {
      let g = new Guard(0);
      g.logits = data.logits;
      g.models = data.models.map((m) => Object.assign(new L.Brain(1), m));
      return g;
    }
  }
  return { Guard, candidates, propose };
})();
if (typeof module !== "undefined") module.exports = Research;
