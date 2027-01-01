// Bounded fallback after the neural beams stall. Avoid repeating equivalent states.
// All primitives either shrink a list, preserve length or produce a singleton.
function finishSearch(L, model, pairs, delta) {
  const xs = pairs.map((p) => p[0]),
    ys = pairs.map((p) => p[1]);
  const seen = new Map(),
    goal = JSON.stringify(ys);
  let total = 0;
  function visit(state, plan, steps) {
    const key = JSON.stringify(state);
    if (key === goal) return { plan, steps, code: L.source(plan) };
    if (
      plan.length === 4 ||
      seen.get(key) <= plan.length ||
      state.some((v, i) => ys[i].length > Math.max(1, v.length))
    )
      return;
    seen.set(key, plan.length);
    const x = L.features(xs, state, ys, plan);
    const z = L.policy(model, x, delta);
    const order = L.ops.map((_, a) => a).sort((i, j) => z[j] - z[i]);
    for (let a of order) {
      total++;
      const next = L.apply(state, a);
      if (!L.safe(next)) continue;
      const result = visit(next, plan.concat(a), steps.concat({ x, a }));
      if (result) return result;
    }
  }
  const match = visit(xs, [], []);
  return { ...(match || { code: "" }), total, repairs: 0, complete: true };
}
if (typeof module !== "undefined") module.exports = finishSearch;
