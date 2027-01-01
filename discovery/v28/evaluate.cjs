const generator = require("./tasks.cjs");
const L = require("./search.js");
const wide = process.argv.includes("--wide");
const create = require("./adapt.js");
const models = wide
  ? {
      distance: null,
      narrow: require("./anchor.json"),
      adaptive: require("./anchor.json"),
    }
  : {
      distance: null,
      supervised: require("./anchor.json"),
      feedback: require("./planner.json"),
    };
const { sample, make } = generator(wide ? 281975 : 19384),
  used = new Set();
while (used.size < 160) {
  const { a, trace } = make(wide ? 4 : true);
  if (used.has(a.join())) continue;
  used.add(a.join());
  const pairs = trace[0].map((v, i) => [v, trace.at(-1)[i]]);
  const xs = [
    [],
    [0],
    [-3, 3, 3, -3],
    [4, -7],
    ...Array.from({ length: 12 }, sample),
  ];
  const ys = a.reduce(L.apply, xs);
  const cases = {};
  for (let [k, m] of Object.entries(models)) {
    const { plan, total, repairs, code } = wide
      ? create(L, m).infer(pairs, null, k !== "narrow")
      : L.solve(pairs, m, null, 6, 3, 360);
    cases[k] = { plan, total, repairs, code };
  }
  console.log(JSON.stringify({ a, pairs, xs, ys, cases }));
}
