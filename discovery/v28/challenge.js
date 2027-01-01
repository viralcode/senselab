// Ask for one distinguishing observation instead of silently preferring a spurious rule.
function challenge(L, pairs, plan) {
  const probes = [
    [],
    [0],
    [2, -3, 2, 0, 5],
    [-5, -2, 4, 3],
    [1, 1, 1],
    [7, -6, 0, 5, -4, 3, 2, 1],
  ].filter((v) => !pairs.some(([x]) => L.same(x, v)));
  const original = pairs.map((p) => p[0]),
    ys = pairs.map((p) => p[1]);
  function run(xs, actions) {
    for (const a of actions) {
      xs = L.apply(xs, a);
      if (!L.safe(xs)) return null;
    }
    return xs;
  }
  const reference = run(probes, plan);
  if (!reference) return null;
  const counts = probes.map(() => 0);
  function compare(other) {
    if (L.same(plan, other) || !L.same(run(original, other), ys)) return;
    const predicted = run(probes, other);
    if (!predicted) return;
    for (let i = 0; i < counts.length; i++)
      counts[i] += Number(!L.same(reference[i], predicted[i]));
  }
  for (let i = 0; i <= plan.length; i++) {
    const left = plan.slice(0, i),
      right = plan.slice(i);
    if (right.length) compare(left.concat(right.slice(1)));
    for (let a = 0; a < L.ops.length; a++) {
      if (right.length) compare(left.concat(a, right.slice(1)));
      if (plan.length < 4) compare(left.concat(a, right));
    }
  }
  const best = Math.max(0, ...counts);
  return best ? probes[counts.indexOf(best)] : null;
}
if (typeof module !== "undefined") module.exports = challenge;
