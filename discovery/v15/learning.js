"use strict";
// Learner boundary. Inputs are six binary controls, a consequence and a stated sensor reliability.
const Learning = (() => {
  const D = 22,
    H = 4,
    P = H * (D + 1) + 1,
    cap = 6;
  const array = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const bce = (p, y) => -Math.log(Math.max(1e-9, y ? p : 1 - p));
  const report = (p, t) => 1 - t + (2 * t - 1) * p;
  const loss = (p, r) => bce(report(p, r.trust), r.y);
  const features = array(64, (x) => {
    const v = array(6, (i) => ((x >> i) & 1) * 2 - 1);
    for (let i = 0; i < 6; i++)
      for (let j = 0; j < i; j++) v.push(0.55 * v[i] * v[j]);
    return [...v, 1];
  });
  const distance = array(64, (a) =>
    array(64, (b) => {
      let d = a ^ b,
        n = 0;
      while (d) {
        n += d & 1;
        d >>= 1;
      }
      return n;
    }),
  );
  function expert(id, key, random) {
    return {
      id,
      key,
      w: array(P, () => 0.45 * (random() - 0.5)),
      reliability: 0.5,
      uses: 0,
      errors: 0,
      contradictions: 0,
      surprise: 0,
      history: [],
      links: {},
    };
  }
  function forward(e, x) {
    const v = features[x],
      w = e.w;
    let l = w[P - 1];
    const h = array(H, (j) => {
      let s = 0;
      for (let d = 0; d < D; d++) s += v[d] * w[j * D + d];
      s = Math.tanh(s);
      l += s * w[D * H + j];
      return s;
    });
    return { e, h, l };
  }
  function back(f, x, g, lr) {
    const w = f.e.w,
      v = features[x];
    for (let j = 0; j < H; j++) {
      const d = g * (1 - f.h[j] ** 2) * w[D * H + j];
      for (let k = 0; k < D; k++) w[j * D + k] -= lr * d * v[k];
      w[D * H + j] -= lr * g * f.h[j];
    }
    w[P - 1] -= lr * g;
  }
  // Enumerate competing falsifiable rules over the inputs. There are no simulator names or labels here.
  const rules = [];
  for (let i = 0; i < 6; i++)
    for (let a of [0, 1]) {
      rules.push({ i, a });
      for (let j = 0; j < i; j++) {
        for (let b of [0, 1])
          for (let op of ["and", "or"]) rules.push({ i, a, j, b, op });
        rules.push({ i, a, j, b: 1, op: "xor" });
      }
    }
  for (const r of rules)
    r.y = array(64, (x) => {
      const a = ((x >> r.i) & 1) === r.a,
        b = ((x >> r.j) & 1) === r.b;
      return +(r.op === "and"
        ? a && b
        : r.op === "or"
          ? a || b
          : r.op === "xor"
            ? a !== b
            : a);
    });
  function describe(r, labels) {
    const lit = (i, a) => (a ? "" : "not ") + labels[i];
    return lit(r.i, r.a) + (r.op ? " " + r.op + " " + lit(r.j, r.b) : "");
  }
  class Brain {
    constructor(seed = 1, mode = "full") {
      this.mode = mode;
      this.seed = seed;
      this.nodes = [];
      this.next = 0;
      this.log = [];
      this.events = [];
      this.errors = [];
      this.pending = null;
      this.lastBirth = -9;
      this.evidence = rules.map(() => 0);
      const n = mode === "single" ? 1 : mode === "fixed" ? cap : 2;
      for (let i = 0; i < n; i++)
        this.add(this.create([0, 63, 21, 42, 12, 51][i]));
    }
    random() {
      this.seed = (Math.imul(1664525, this.seed) + 1013904223) >>> 0;
      return this.seed / 4294967296;
    }
    create(x) {
      return expert(this.next++, x, () => this.random());
    }
    add(e) {
      for (let other of this.nodes) {
        other.links[e.id] = 0.22;
        e.links[other.id] = 0.22;
      }
      this.nodes.push(e);
    }
    route(x) {
      const active = this.nodes
        .map((e) => ({
          e,
          r: Math.exp(-0.42 * distance[x][e.key] + 1.5 * (e.reliability - 0.5)),
        }))
        .sort((a, b) => b.r - a.r)
        .slice(0, 3);
      const sum = active.reduce((s, i) => s + i.r, 0);
      return active.map(({ e, r }) => ({ ...forward(e, x), a: r / sum }));
    }
    predict(x) {
      const fs = this.route(x),
        scale =
          this.mode === "isolated" ? 0 : 0.42 / Math.max(1, fs.length - 1);
      let z = 0;
      for (let i of fs) {
        let v = i.l;
        for (let j of fs)
          if (i !== j) v += scale * Math.tanh(i.e.links[j.e.id]) * j.l;
        z += i.a * v;
      }
      const p = sigmoid(z);
      return { p, fs, scale };
    }
    train(r, lr = 0.24) {
      const { p, fs, scale } = this.predict(r.x);
      const q = report(p, r.trust);
      const g =
        ((q - r.y) * (2 * r.trust - 1) * p * (1 - p)) /
        Math.max(q * (1 - q), 1e-8);
      // Accumulate incoming derivatives before any parameters move.
      for (let j of fs) {
        j.grad = j.a;
        if (this.mode !== "stop")
          for (let i of fs)
            if (i !== j) j.grad += scale * i.a * Math.tanh(i.e.links[j.e.id]);
      }
      for (let i of fs) {
        for (let j of fs)
          if (i !== j) {
            const t = i.e.links[j.e.id];
            i.e.links[j.e.id] = Math.max(
              -2,
              Math.min(
                2,
                t - lr * g * i.a * scale * (1 - Math.tanh(t) ** 2) * j.l,
              ),
            );
          }
        back(i, r.x, g * i.grad, lr);
      }
    }
    hypotheses() {
      let scores = this.evidence
        .map((s, i) => ({ i, s: s - (rules[i].op ? 0.45 : 0) }))
        .sort((a, b) => b.s - a.s);
      const best = scores[0].s;
      let sum = 0;
      for (let h of scores) {
        h.weight = Math.exp(h.s - best);
        sum += h.weight;
      }
      for (let h of scores) h.weight /= sum;
      return scores;
    }
    suggest(pool) {
      const hyps = this.hypotheses();
      const freq = Array(64).fill(0);
      for (const r of this.log.slice(-48)) freq[r.x]++;
      let best = null;
      for (let x of pool) {
        const { p, fs } = this.predict(x);
        const prior = hyps.reduce((s, h) => s + h.weight * rules[h.i].y[x], 0);
        const spread = fs.reduce(
          (s, f) => s + f.a * (sigmoid(f.l) - p) ** 2,
          0,
        );
        const score =
          (prior * (1 - prior) + spread + 0.35 * p * (1 - p) + 0.1) /
          (1 + freq[x]);
        if (!best || score > best.score) best = { x, score, p, prior, spread };
      }
      return best;
    }
    plan(current) {
      // Imagine two successive single toggles, maximizing reward minus a cost for changing controls.
      let best = null;
      for (let i = -1; i < 6; i++)
        for (let j = -1; j < 6; j++) {
          const x = i < 0 ? current : current ^ (1 << i),
            y = j < 0 ? x : x ^ (1 << j);
          const p = this.predict(x).p,
            q = this.predict(y).p,
            value = p + 0.8 * q - 0.04 * ((i >= 0) + 0.8 * (j >= 0));
          if (!best || value > best.value) best = { x, y, p, q, value };
        }
      return best;
    }
    shadow(r, lr) {
      let f = forward(this.pending.node, r.x),
        p = sigmoid(f.l),
        q = report(p, r.trust);
      back(
        f,
        r.x,
        ((q - r.y) * (2 * r.trust - 1) * p * (1 - p)) /
          Math.max(1e-8, q * (1 - q)),
        lr,
      );
    }
    learn(r) {
      if (
        !Number.isInteger(r.x) ||
        r.x < 0 ||
        r.x > 63 ||
        ![0, 1].includes(r.y) ||
        !(r.trust > 0.5 && r.trust <= 1)
      )
        throw Error("Invalid evidence");
      const { p, fs } = this.predict(r.x),
        n = this.log.length + 1;
      const error = loss(p, r);
      const entry = { ...r, p, error, active: fs.map((f) => f.e.id) };
      this.log.push(entry);
      for (let h = 0; h < rules.length; h++) {
        const prob = rules[h].y[r.x] ? 0.88 : 0.12;
        this.evidence[h] = 0.94 * this.evidence[h] - loss(prob, r);
      }
      for (let f of fs) {
        const e = f.e,
          v = sigmoid(f.l),
          s = loss(v, r);
        e.reliability = 0.88 * e.reliability + 0.12 * (1 - Math.abs(v - r.y));
        e.uses++;
        e.surprise = 0.8 * e.surprise + 0.2 * s;
        if (v >= 0.5 !== !!r.y) e.errors++;
        if (Math.abs(v - r.y) > 0.7) e.contradictions++;
        e.history.push({ n, p: v, y: r.y, source: r.source });
        if (e.history.length > 24) e.history.shift();
      }
      if (this.pending) {
        const c = this.pending;
        // Future, previously untested configurations only. Score BEFORE updating either model.
        if (!c.seen.includes(r.x)) {
          const guess = sigmoid(forward(c.node, r.x).l);
          c.gain += error - loss(0.65 * p + 0.35 * guess, r);
          c.seen.push(r.x);
          c.count++;
        }
        this.shadow(r, 0.18);
        if (c.count >= 6 || n - c.start >= 16) {
          const keep = c.count >= 6 && c.gain / c.count > 0.006;
          if (keep) this.add(c.node);
          this.events.push({
            n,
            id: c.node.id,
            kind: keep ? "kept" : "rejected",
            gain: c.count ? c.gain / c.count : 0,
          });
          this.pending = null;
        }
      }
      this.train(r);
      // Replay a recent report and one from the long-term reservoir, never the held-out probes.
      if (n > 1) {
        this.train(
          this.log[n - 2 - Math.floor(this.random() * Math.min(12, n - 1))],
          0.13,
        );
        this.train(this.log[Math.floor(this.random() * (n - 1))], 0.07);
      }
      this.errors.push(r.trust >= 0.8 && error > 0.69 ? r.x : -1);
      if (this.errors.length > 7) this.errors.shift();
      const misses = [...new Set(this.errors.filter((x) => x >= 0))];
      if (
        !this.pending &&
        this.nodes.length < cap &&
        n >= 7 &&
        n - this.lastBirth >= 9 &&
        misses.length >= 3 &&
        !["single", "fixed", "nogrow"].includes(this.mode)
      ) {
        this.lastBirth = n;
        this.pending = {
          node: this.create(misses.at(-1)),
          gain: 0,
          count: 0,
          seen: [...new Set(this.log.map((x) => x.x))],
          start: n,
        };
        for (const s of this.log.slice(-7)) this.shadow(s, 0.23);
        this.events.push({ n, kind: "proposed", id: this.pending.node.id });
        this.errors = [];
      }
      return entry;
    }
  }
  return {
    Brain,
    features,
    distance,
    rules,
    describe,
    loss,
    bce,
    cap,
    P,
    forward,
    back,
  };
})();
if (typeof module !== "undefined") module.exports = Learning;
