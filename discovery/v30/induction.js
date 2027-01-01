// Small executable algebra for offline program discovery. The evaluator, Python
// renderer and JS exporter are separate. No user text is evaluated as JS.
function programLibrary() {
  const ops = new Map();
  function op(name, from, to, apply, python, js) {
    ops.set(name, { name, from, to, apply, python, js });
  }
  const int = (x) => Number.isSafeInteger(x) && Math.abs(x) <= 1e9;
  function type(v) {
    if (int(v)) return "n";
    if (
      typeof v === "string" &&
      v.length <= 300 &&
      /^[\x20-\x7e\n\t\r]*$/.test(v)
    )
      return "s";
    if (Array.isArray(v) && v.length <= 80) {
      if (!v.length) return "empty";
      if (v.every(int)) return "ns";
      if (
        v.every((x) => typeof x === "string" && type(x) === "s") &&
        v.join("").length < 800
      )
        return "ss";
    }
    return null;
  }
  const fits = (v, t) =>
    type(v) === t || (type(v) === "empty" && ["ns", "ss"].includes(t));
  const shape = (values) =>
    ["n", "s", "ns", "ss"].find((t) => values.every((v) => fits(v, t)));
  for (const [name, fn, py, js] of [
    ["positive", (x) => x > 0, "x > 0", "x>0"],
    ["nonnegative", (x) => x >= 0, "x >= 0", "x>=0"],
    ["negative", (x) => x < 0, "x < 0", "x<0"],
    ["nonzero", (x) => x !== 0, "x != 0", "x!==0"],
    ["even", (x) => x % 2 === 0, "x % 2 == 0", "x%2===0"],
    ["odd", (x) => x % 2 !== 0, "x % 2 != 0", "x%2!==0"],
  ])
    op(
      name,
      "ns",
      "ns",
      (a) => a.filter(fn),
      "[x for x in v if " + py + "]",
      "v.filter(x=>" + js + ")",
    );
  for (const [name, fn, py, js] of [
    ["abs", Math.abs, "abs(x)", "Math.abs(x)"],
    ["square", (x) => x * x, "x * x", "x*x"],
    ["double", (x) => 2 * x, "2 * x", "2*x"],
    ["triple", (x) => 3 * x, "3 * x", "3*x"],
    ["negate", (x) => -x, "-x", "-x"],
    ["increment", (x) => x + 1, "x + 1", "x+1"],
  ])
    op(
      name,
      "ns",
      "ns",
      (a) => a.map(fn),
      "[ " + py + " for x in v]",
      "v.map(x=>" + js + ")",
    );
  for (const t of ["ns", "ss"]) {
    const prefix = t === "ns" ? "" : "words.";
    op(
      prefix + "unique",
      t,
      t,
      (a) => [...new Set(a)],
      "list(dict.fromkeys(v))",
      "[...new Set(v)]",
    );
    op(
      prefix + "sort",
      t,
      t,
      (a) => [...a].sort(t === "ns" ? (x, y) => x - y : undefined),
      "sorted(v)",
      t === "ns" ? "[...v].sort((a,b)=>a-b)" : "[...v].sort()",
    );
    op(
      prefix + "reverse",
      t,
      t,
      (a) => a.slice().reverse(),
      "v[::-1]",
      "[...v].reverse()",
    );
    op(prefix + "length", t, "n", (a) => a.length, "len(v)", "v.length");
    op(prefix + "first3", t, t, (a) => a.slice(0, 3), "v[:3]", "v.slice(0,3)");
    op(prefix + "tail", t, t, (a) => a.slice(1), "v[1:]", "v.slice(1)");
  }
  op(
    "sum",
    "ns",
    "n",
    (a) => a.reduce((x, y) => x + y, 0),
    "sum(v)",
    "v.reduce((x,y)=>x+y,0)",
  );
  op(
    "differences",
    "ns",
    "ns",
    (a) => a.slice(1).map((v, i) => v - a[i]),
    "[b - a for a, b in zip(v, v[1:])]",
    "v.slice(1).map((b,i)=>b-v[i])",
  );
  op(
    "prefix",
    "ns",
    "ns",
    (a) => {
      let s = 0;
      return a.map((x) => (s += x));
    },
    "[sum(v[:i+1]) for i in range(len(v))]",
    "v.map((_,i)=>v.slice(0,i+1).reduce((x,y)=>x+y,0))",
  );
  op(
    "words",
    "s",
    "ss",
    (v) => (v.trim() ? v.trim().split(/\s+/) : []),
    "v.split()",
    "v.trim()?v.trim().split(/\\s+/):[]",
  );
  op("trim", "s", "s", (v) => v.trim(), "v.strip()", "v.trim()");
  op("lower", "s", "s", (v) => v.toLowerCase(), "v.lower()", "v.toLowerCase()");
  op("upper", "s", "s", (v) => v.toUpperCase(), "v.upper()", "v.toUpperCase()");
  op(
    "mirror",
    "s",
    "s",
    (v) => [...v].reverse().join(""),
    "v[::-1]",
    "[...v].reverse().join('')",
  );
  op("chars", "s", "ss", (v) => [...v], "list(v)", "[...v]");
  op("size", "s", "n", (v) => v.length, "len(v)", "v.length");
  op(
    "clean",
    "ss",
    "ss",
    (v) => v.map((s) => s.trim()),
    "[s.strip() for s in v]",
    "v.map(s=>s.trim())",
  );
  op(
    "nonempty",
    "ss",
    "ss",
    (v) => v.filter(Boolean),
    "[s for s in v if s]",
    "v.filter(Boolean)",
  );
  op(
    "lowercase",
    "ss",
    "ss",
    (v) => v.map((s) => s.toLowerCase()),
    "[s.lower() for s in v]",
    "v.map(s=>s.toLowerCase())",
  );
  op(
    "lengths",
    "ss",
    "ns",
    (v) => v.map((s) => s.length),
    "[len(s) for s in v]",
    "v.map(s=>s.length)",
  );
  op("join", "ss", "s", (v) => v.join(" "), " ' '.join(v)", "v.join(' ')");
  op("concat", "ss", "s", (v) => v.join(""), "''.join(v)", "v.join('')");
  op("hyphenate", "ss", "s", (v) => v.join("-"), "'-'.join(v)", "v.join('-')");
  function valid(path) {
    return (
      Array.isArray(path) &&
      path.length > 0 &&
      path.length <= 20 &&
      path.every(
        (p, i) =>
          ops.has(p) && (!i || ops.get(path[i - 1]).to === ops.get(p).from),
      )
    );
  }
  function emit(path, lang = "python") {
    if (!valid(path)) throw Error("Invalid operation chain");
    return lang === "js"
      ? "function solve(data) {\n  let v = data;\n" +
          path.map((k) => "  v = " + ops.get(k).js + ";\n").join("") +
          "  return v;\n}\n"
      : "def solve(data):\n    v = data\n" +
          path
            .map((k) => "    v = " + ops.get(k).python.trim() + "\n")
            .join("") +
          "    return v\n";
  }
  function apply(path, v) {
    for (const k of path) {
      const op = ops.get(k);
      if (!fits(v, op.from)) return undefined;
      v = op.apply(v);
      if (!fits(v, op.to)) return undefined;
    }
    return v;
  }
  function signature(values) {
    return JSON.stringify(values);
  }
  // Iterative deepening. Collapse intermediate states that agree on all
  // observed examples. The extra test is never added to this table.
  function discover(
    rows,
    skills = [],
    limit = 5,
    budget = 35000,
    contrast = null,
  ) {
    if (
      rows.length < 3 ||
      rows.length > 5 ||
      rows.some((t) => !Array.isArray(t.args) || t.args.length !== 1)
    )
      return null;
    const inputs = rows.map((r) => r.args[0]),
      outputs = rows.map((r) => r.want);
    const from = shape(inputs),
      to = shape(outputs);
    if (!from || !to || from === "n" || new Set(inputs.map(signature)).size < 3)
      return null;
    const target = signature(outputs);
    const actions = new Map();
    for (const s of skills)
      if (valid(s.path) && s.path.length > 1)
        actions.set(s.path.join("/"), s.path);
    for (const k of ops.keys()) actions.set(k, [k]);
    const byType = {};
    for (const path of actions.values()) {
      const first = ops.get(path[0]),
        last = ops.get(path.at(-1));
      (byType[first.from] ??= []).push({ path, to: last.to });
    }
    const probes = contrast ? crossChecks(contrast) : [];
    let attempts = 0;
    const seen = new Map();
    function walk(values, t, path, remaining, units) {
      if (path.length && t === to && signature(values) === target) {
        if (!contrast)
          return {
            code: emit(path),
            path,
            attempts,
            units,
            origin: "Discovered pipeline",
          };
        for (const { args, want } of probes) {
          const answer = apply(path, args[0]);
          if (answer !== undefined && signature(answer) !== signature(want))
            return { code: emit(contrast), args, first: want, second: answer };
        }
      }
      if (!remaining || attempts >= budget) return null;
      const key =
        t +
        signature(values) +
        (contrast ? signature(probes.map((p) => apply(path, p.args[0]))) : "");
      if ((seen.get(key) ?? -1) >= remaining) return null;
      seen.set(key, remaining);
      for (const action of byType[t] || []) {
        if (
          (remaining === 1 && action.to !== to) ||
          path.length + action.path.length > 20
        )
          continue;
        if (++attempts > budget) return null;
        const next = values.map((v) => apply(action.path, v));
        if (next.includes(undefined)) continue;
        const r = walk(
          next,
          action.to,
          path.concat(action.path),
          remaining - 1,
          units + 1,
        );
        if (r) return r;
      }
      return null;
    }
    for (let d = 1; d <= limit && attempts < budget; d++) {
      const result = walk(inputs, from, [], d, 0);
      if (result) return result;
    }
    return null;
  }
  function crossChecks(path) {
    const domain = ops.get(path[0]).from;
    const probes =
      {
        ns: [[], [0, -2, 2, 2, 7], [-4, -1, 8, 3, 0, 3, 1], [5]],
        ss: [[], ["", " B ", "aa", "B", ""], ["x", "X", "a", "a"], ["   "]],
        s: ["", "  apple   Apple one ", "AC b a 9 b", "a\tb\nccc"],
      }[domain] || [];
    return probes
      .map((input) => ({ args: [input], want: apply(path, input) }))
      .filter((r) => r.want !== undefined);
  }
  return { discover, emit, valid, apply, crossChecks, ops };
}
if (typeof module !== "undefined") module.exports = programLibrary;
