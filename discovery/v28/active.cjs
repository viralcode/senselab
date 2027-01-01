const generator = require("./tasks.cjs"),
  L = require("./search.js"),
  challenge = require("./challenge.js");
const complete = process.argv.includes("--exact");
const lab = require("./adapt.js")(
  L,
  require("./anchor.json"),
  complete ? require("./exact.js") : null,
);
const { sample, make } = generator(complete ? 2803047 : 295704);
const baseline = require("./adapt.js")(
  L,
  null,
  complete ? require("./exact.js") : null,
);
const used = new Set();
while (used.size < 160) {
  const { a, trace } = make(4);
  if (used.has(a.join())) continue;
  used.add(a.join());
  // Verify that this fixed seed has disjoint probe and evaluation inputs.
  const xs = Array.from({ length: 16 }, sample);
  const ys = a.reduce(L.apply, xs);
  const pairs = trace[0].map((v, i) => [v, trace.at(-1)[i]]);
  const initial = lab.infer(pairs);
  const ask = initial.code ? challenge(L, pairs, initial.plan) : null;
  if (ask && xs.some((x) => L.same(x, ask))) throw Error("Leaked probe");
  const extended = ask
    ? pairs.concat([[ask, a.reduce(L.apply, [ask])[0]]])
    : pairs;
  const refined = ask ? lab.infer(extended) : initial;
  const cases = { initial, refined };
  if (complete) {
    const plain = baseline.infer(pairs);
    const query = challenge(L, pairs, plain.plan);
    if (query && xs.some((x) => L.same(x, query)))
      throw Error("Leaked baseline probe");
    cases.distance = plain;
    cases.distance_refined = query
      ? baseline.infer(pairs.concat([[query, a.reduce(L.apply, [query])[0]]]))
      : plain;
  }
  console.log(
    JSON.stringify({ a, pairs, xs, ys, ask, cases }, (k, v) =>
      k === "steps" ? undefined : v,
    ),
  );
}
