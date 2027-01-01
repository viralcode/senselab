"use strict";
const { ops, features, distance, same, apply, safe } = require("./search.js");
function generator(seed) {
  let state = seed;
  const int = (n) => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return Math.floor((n * state) / 4294967296);
  };
  const sample = () => Array.from({ length: 4 + int(6) }, () => int(15) - 7);
  function make(test) {
    for (;;) {
      const length = test === 4 ? 4 : test ? 3 : 1 + int(3);
      let a = Array.from({ length }, () => int(ops.length));
      const hash = a.reduce((s, i) => s * ops.length + i, 0);
      if (test !== 4 && (length === 3 && hash % 7 === 0) !== test) continue;
      const start = Array.from({ length: 4 }, sample);
      if (new Set(start.map((x) => JSON.stringify(x))).size !== 4) continue;
      let trace = [start];
      for (let i of a) {
        const xs = apply(trace.at(-1), i);
        if (
          !safe(xs) ||
          trace.some((x) => same(x, xs)) ||
          xs.every((v) => !v.length)
        )
          break;
        trace.push(xs);
      }
      if (trace.length !== length + 1) continue;
      return { trace, a };
    }
  }
  return { sample, make };
}
function train(count) {
  const { make } = generator(2808);
  let n = 0;
  while (n < count) {
    const { trace, a } = make(false),
      ys = trace.at(-1);
    for (const [i, label] of a.entries()) {
      const xs = trace[i],
        x = features(trace[0], xs, ys, a.slice(0, i));
      const rewards = ops.map((_, j) => {
        const candidate = apply(xs, j);
        if (!safe(candidate)) return -1;
        if (same(candidate, ys)) return 1;
        return 0.25 * (distance(xs, ys) - distance(candidate, ys));
      });
      process.stdout.write(JSON.stringify([...x, label, ...rewards]) + "\n");
      if (++n === count) return;
    }
  }
}
if (require.main === module) train(48000);
module.exports = generator;
