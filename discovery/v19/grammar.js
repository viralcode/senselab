// Restricted loop language. Every interpreter instruction has a fixed Python spelling.
function loopGrammar() {
  const tags = [
    "s",
    "x",
    "p",
    "i",
    "0",
    "1",
    "abs",
    "square",
    "positive",
    "even",
    "add",
    "sub",
    "mul",
    "max",
    "min",
    "peak",
  ];
  const leaves = [
    (s) => s,
    (_, x) => x,
    (_, x, p) => p,
    (_, x, p, i) => i,
    () => 0,
    () => 1,
  ];
  const unary = [
    [Math.abs, (a) => "abs(" + a + ")"],
    [(a) => a * a, (a) => "(" + a + " ** 2)"],
    [(a, x) => (x > 0 ? a : 0), (a) => "(" + a + " if x > 0 else 0)"],
    [
      (a, x) => (x % 2 === 0 ? a : 0),
      (a) => "(" + a + " if x % 2 == 0 else 0)",
    ],
  ];
  const binary = [
    [(a, b) => a + b, (a, b) => "(" + a + " + " + b + ")"],
    [(a, b) => a - b, (a, b) => "(" + a + " - " + b + ")"],
    [(a, b) => a * b, (a, b) => "(" + a + " * " + b + ")"],
    [Math.max, (a, b) => "max(" + a + ", " + b + ")"],
    [Math.min, (a, b) => "min(" + a + ", " + b + ")"],
  ];
  let pool;
  function build() {
    if (pool) return pool;
    let layers = [
      leaves.map((fn, i) => ({
        fn,
        mask: 1 << i,
        py: tags[i],
        size: 0,
        op: i,
      })),
    ];
    const valid = (v) => (v.mask & 15) !== 0;
    for (let n = 1; n <= 3; n++) {
      const cur = [];
      for (let a of layers[n - 1])
        for (let k = 0; k < unary.length; k++) {
          if (
            k < 2 &&
            (a.op === 6 || (a.op === 7 && k === 0) || a.op === 4 || a.op === 5)
          )
            continue;
          if (k >= 2 && (a.op === k + 6 || a.op === 4)) continue;
          const [op, spell] = unary[k];
          const fn = (s, x, p, i) => op(a.fn(s, x, p, i), x);
          cur.push({
            fn,
            mask: a.mask | (1 << (6 + k)),
            py: spell(a.py),
            size: n,
            op: 6 + k,
          });
        }
      for (let j = 0; j < n; j++) {
        for (const a of layers[j])
          for (const b of layers[n - 1 - j]) {
            if (!valid(a) && !valid(b)) continue;
            // At three operations restrict a terminal branch to state, value or zero.
            if (
              n === 3 &&
              ((!a.size && ![0, 1, 4].includes(a.op)) ||
                (!b.size && ![0, 1, 4].includes(b.op)))
            )
              continue;
            for (let k = 0; k < 5; k++) {
              if (k !== 1 && (j > b.size || (j === b.size && a.py > b.py)))
                continue;
              if (k <= 2 && (b.op === 4 || (a.op === 4 && k !== 1))) continue;
              if (k === 2 && (a.op === 5 || b.op === 5 || a.py === b.py))
                continue;
              if (k !== 0 && a.py === b.py) continue;
              const [op, spell] = binary[k];
              const fn = (s, x, p, i) => op(a.fn(s, x, p, i), b.fn(s, x, p, i));
              cur.push({
                fn,
                mask: a.mask | b.mask | (1 << (10 + k)),
                py: spell(a.py, b.py),
                size: n,
                op: 10 + k,
              });
            }
          }
      }
      layers.push(cur);
    }
    // Require x explicitly or via a conditional on x.
    pool = layers
      .flat()
      .filter((a) => a.mask & ((1 << 1) | (1 << 8) | (1 << 9)));
    return pool;
  }
  function execute(e, xs, peak = false, trace = null) {
    let s = 0,
      p = 0,
      best = 0,
      i = 0;
    for (const x of xs) {
      const before = s;
      s = e.fn(s, x, p, ++i);
      if (!Number.isSafeInteger(s) || Math.abs(s) > 1e12) return null;
      best = Math.max(best, s);
      if (trace) trace.push([i, x, p, before, s, best]);
      p = x;
    }
    return peak ? best : s;
  }
  function python(e, peak) {
    return [
      "def solve(values):",
      "    s = 0",
      ...(e.mask & 4 ? ["    p = 0"] : []),
      ...(peak ? ["    best = 0"] : []),
      e.mask & 8
        ? "    for i, x in enumerate(values, 1):"
        : "    for x in values:",
      "        s = " + e.py,
      ...(peak ? ["        best = max(best, s)"] : []),
      ...(e.mask & 4 ? ["        p = x"] : []),
      "    return " + (peak ? "best" : "s"),
      "",
    ].join("\n");
  }
  function features(xs, y) {
    const z = [...xs],
      n = xs.length,
      sum = z.reduce((a, b) => a + b, 0),
      a = z[0] ?? 0,
      b = z.at(-1) ?? 0,
      mag = z.reduce((a, b) => a + Math.abs(b), 0);
    const ls = (t) => (Math.sign(t) * Math.log1p(Math.abs(t))) / 3;
    return [
      n / 8,
      ls(a),
      ls(b),
      ls(Math.min(...z, 0)),
      ls(Math.max(...z, 0)),
      ls(sum),
      ls(mag),
      ls(y),
      +(y === 0),
      +(y === b),
      +(y === sum),
      +(y === a),
      +(y >= 0),
      +(y >= Math.max(0, ...z)),
      +(y === n),
      ls(y - sum),
      ls(y - b),
      ls(y - mag),
      ls(z.filter((x) => x > 0).length),
      ls(z.filter((x) => x % 2 === 0).length),
      +z.includes(y),
      ...Array.from({ length: 8 }, (_, i) => ls(z[i] || 0)),
    ];
  }
  return { tags, build, execute, python, features };
}
if (typeof module !== "undefined") module.exports = loopGrammar;
