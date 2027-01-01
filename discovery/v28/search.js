// Only integer lists enter this interpreter. No expression evaluation or user code.
const Lab28 = (() => {
  const ops = [
    ["[x+1 for x in v]", (v) => v.map((x) => x + 1)],
    ["[x-1 for x in v]", (v) => v.map((x) => x - 1)],
    ["[2*x for x in v]", (v) => v.map((x) => 2 * x)],
    ["[-x for x in v]", (v) => v.map((x) => -x)],
    ["[abs(x) for x in v]", (v) => v.map(Math.abs)],
    ["[x*x for x in v]", (v) => v.map((x) => x * x)],
    ["[x for x in v if x>0]", (v) => v.filter((x) => x > 0)],
    ["[x for x in v if x%2==0]", (v) => v.filter((x) => x % 2 === 0)],
    ["[x for x in v if x%2]", (v) => v.filter((x) => x % 2 !== 0)],
    ["v[::-1]", (v) => v.slice().reverse()],
    ["sorted(v)", (v) => v.slice().sort((x, y) => x - y)],
    ["list(dict.fromkeys(v))", (v) => Array.from(new Set(v))],
    ["v[::2]", (v) => v.filter((_, i) => i % 2 === 0)],
    ["v[1:]+v[:1]", (v) => v.slice(1).concat(v.slice(0, 1))],
    [
      "[b-a for a,b in zip(v,v[1:])]",
      (v) => v.slice(1).map((x, i) => x - v[i]),
    ],
    [
      "[sum(v[:i+1]) for i in range(len(v))]",
      (v) => {
        let s = 0;
        return v.map((x) => (s += x));
      },
    ],
    [
      "[max(v[:i+1]) for i in range(len(v))]",
      (v) => {
        let s = -Infinity;
        return v.map((x) => (s = Math.max(s, x)));
      },
    ],
    [
      "[a+b for a,b in zip(v,v[1:])]",
      (v) => v.slice(1).map((x, i) => x + v[i]),
    ],
    [
      "[v.count(x) for x in v]",
      (v) => v.map((x) => v.filter((y) => y === x).length),
    ],
    ["[sum(v)]", (v) => [v.reduce((s, x) => s + x, 0)]],
    ["[len(v)]", (v) => [v.length]],
  ];
  const N = ops.length,
    apply = (xs, a) => xs.map((v) => ops[a][1](v)),
    same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const safe = (xs) =>
    xs.every((v) =>
      v.every((x) => Number.isSafeInteger(x) && Math.abs(x) <= 1e9),
    );
  function source(plan) {
    return [
      "def solve(v):",
      ...plan.map((i) => "    v = " + ops[i][0]),
      "    return v",
      "",
    ].join("\n");
  }
  function stats(v) {
    const k = v.length || 1,
      sum = v.reduce((s, x) => s + x, 0);
    return [
      v.length / 12,
      new Set(v).size / k,
      v.filter((x) => x < 0).length / k,
      v.filter((x) => x % 2 === 0).length / k,
      v.filter((x) => x === 0).length / k,
      v.slice(1).filter((x, i) => x >= v[i]).length / k,
      ...[
        v[0] || 0,
        v.at(-1) || 0,
        Math.min(0, ...v),
        Math.max(0, ...v),
        sum / k,
        v.reduce((s, x) => s + Math.abs(x), 0) / k,
      ].map((x) => (Math.sign(x) * Math.log1p(Math.abs(x))) / 4),
    ];
  }
  function features(original, xs, ys, plan) {
    const rows = xs.map((x, i) => {
      const y = ys[i],
        statsCached = stats(y),
        k = Math.max(1, x.length, y.length);
      return [
        ...stats(original[i]),
        ...stats(x),
        ...stats(y),
        ...stats(x).map((s, j) => s - statsCached[j]),
        x.length === y.length ? 1 : 0,
        x.filter((a, j) => a === y[j]).length / k,
        x.filter((a) => y.includes(a)).length / k,
        ...Array.from({ length: 6 }, (_, j) =>
          Math.tanh(((y[j] || 0) - (x[j] || 0)) / 5),
        ),
      ];
    });
    return [
      ...rows[0].map(
        (_, i) => rows.reduce((s, row) => s + row[i], 0) / rows.length,
      ),
      plan.length / 4,
      ...ops.map((_, i) => plan.reduce((s, a) => 0.5 * s + Number(a === i), 0)),
    ];
  }
  function distance(xs, ys) {
    return (
      xs.reduce((s, x, i) => {
        let y = ys[i];
        return (
          s +
          (Math.abs(x.length - y.length) +
            x
              .slice(0, y.length)
              .reduce(
                (a, v, j) =>
                  a + Math.min(1, Math.abs(v - y[j]) / (1 + Math.abs(y[j]))),
                0,
              )) /
            Math.max(1, x.length, y.length)
        );
      }, 0) / xs.length
    );
  }
  function linear(w, b, x) {
    return w.map((row, i) => row.reduce((s, t, j) => s + t * x[j], b[i]));
  }
  function policy(m, x, delta) {
    if (!m) return ops.map(() => 0);
    const h = linear(m.w, m.b, x).map((v) => Math.max(0, v)),
      k = h.length / 4;
    const shared = h.map(
      (v, i) =>
        v +
        m.links[Math.floor(i / k)].reduce(
          (s, a, j) => s + a * h[j * k + (i % k)],
          0,
        ),
    );
    const z = linear(m.out, m.bias, shared);
    return delta
      ? z.map((v, i) => delta[i].reduce((s, a, j) => s + a * x[j], v))
      : z;
  }
  function probs(z) {
    let u = Math.max(...z),
      p = z.map((a) => Math.exp(a - u)),
      s = p.reduce((x, y) => x + y);
    return p.map((a) => a / s);
  }
  function search(original, ys, m, delta, width, depth, budget) {
    let beam = [{ xs: original, plan: [], score: 0 }],
      seen = new Set([JSON.stringify(original)]),
      count = 0;
    if (same(original, ys)) return { plan: [], count };
    for (let t = 0; t < depth; t++) {
      let next = [];
      for (let b of beam) {
        const p = probs(policy(m, features(original, b.xs, ys, b.plan), delta));
        const order = ops.map((_, i) => i).sort((i, j) => p[j] - p[i]);
        for (let a of order) {
          if (count >= budget) return { count };
          count++;
          let xs = apply(b.xs, a);
          if (!safe(xs)) continue;
          const key = JSON.stringify(xs);
          if (seen.has(key)) continue;
          const plan = b.plan.concat(a);
          if (same(xs, ys)) return { plan, count };
          const score = b.score + Math.log(Math.max(p[a], 1e-12));
          next.push({
            xs,
            plan,
            score,
            key,
            rank: score - 1.5 * distance(xs, ys),
          });
        }
      }
      next.sort((a, b) => b.rank - a.rank);
      beam = [];
      for (let b of next) {
        if (!seen.has(b.key)) {
          beam.push(b);
          seen.add(b.key);
        }
        if (beam.length >= width) break;
      }
    }
    return { count };
  }
  function check(pairs) {
    if (!Array.isArray(pairs) || pairs.length < 2 || pairs.length > 12)
      throw Error("Enter 2 to 12 input and output pairs.");
    const seen = new Map();
    for (const pair of pairs) {
      if (
        !Array.isArray(pair) ||
        pair.length !== 2 ||
        !pair.every(
          (v) =>
            Array.isArray(v) &&
            v.length <= 32 &&
            v.every((x) => Number.isSafeInteger(x) && Math.abs(x) <= 1e9),
        )
      )
        throw Error(
          "Each pair needs two integer lists of up to 32 items, with magnitudes up to one billion.",
        );
      const key = JSON.stringify(pair[0]);
      if (seen.has(key)) throw Error("Each input must be different.");
      seen.set(key, true);
    }
  }
  function solve(pairs, m, delta = null, width = 14, depth = 4, budget = 3000) {
    check(pairs);
    const original = pairs.map((p) => p[0]),
      ys = pairs.map((p) => p[1]);
    const active = [0, 1];
    let total = 0,
      repairs = 0;
    while (total < budget) {
      const { plan, count } = search(
        active.map((i) => original[i]),
        active.map((i) => ys[i]),
        m,
        delta,
        width,
        depth,
        budget - total,
      );
      total += count;
      if (!plan) break;
      let xs = original,
        steps = [];
      for (let a of plan) {
        steps.push({
          x: features(
            original,
            xs,
            ys,
            steps.map((s) => s.a),
          ),
          a,
        });
        xs = apply(xs, a);
        if (!safe(xs)) {
          xs = null;
          break;
        }
      }
      if (!xs) break;
      const bad = ys.findIndex((y, i) => !same(y, xs[i]));
      if (bad < 0) return { plan, steps, total, repairs, code: source(plan) };
      if (active.includes(bad)) break;
      active.push(bad);
      repairs++;
    }
    return { total, repairs, code: "" };
  }
  return {
    check,
    ops,
    apply,
    same,
    safe,
    features,
    distance,
    policy,
    probs,
    solve,
    source,
  };
})();
if (typeof module !== "undefined") module.exports = Lab28;
