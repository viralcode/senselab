// Bounded bottom-up search. The guide estimates which operators are useful.
// The search keeps one low-cost expression per distinct behavior on examples.
function parseExamples(text) {
  const rows = text
    .trim()
    .split(/\n/)
    .filter((s) => s.trim())
    .map((line, i) => {
      const pair = line.split(/->|=>|→/);
      const xs = pair[0].split(",").map((x) => x.trim()),
        y = pair[1]?.trim();
      if (
        pair.length !== 2 ||
        xs.length > 3 ||
        ![...xs, y].every(
          (s) => /^-?\d+$/.test(s) && Math.abs(Number(s)) <= 1000000,
        )
      )
        throw Error(
          "Use one to three integers and an output on line " +
            (i + 1) +
            ". Example: 3, 5 -> 8",
        );
      return [xs.map(Number), Number(y)];
    });
  if (
    rows.length < 3 ||
    rows.length > 16 ||
    rows.some(([x]) => x.length !== rows[0][0].length)
  )
    throw Error("Use 3 to 16 examples with the same number of inputs.");
  const seen = new Map();
  for (const [x, y] of rows) {
    if (seen.has(String(x)) && seen.get(String(x)) !== y)
      throw Error("Two identical inputs have different outputs.");
    seen.set(String(x), y);
  }
  if (seen.size < 3) throw Error("Use at least three distinct inputs.");
  return rows;
}
function synthesize(rows, guide) {
  const probabilities = guide(rows);
  const y = rows.map((r) => r[1]),
    arity = rows[0][0].length;
  const ops = ["+", "-", "*", "//", "%", "min", "max", "abs", "square"];
  const priority = ops
    .map((op, i) => ({ i, op, p: probabilities[i] }))
    .sort((a, b) => b.p - a.p);
  const names = ["a", "b", "c"].slice(0, arity);
  const layers = [
    names
      .map((s, i) => ({ s, v: rows.map((r) => r[0][i]), cost: 0 }))
      .concat(
        [0, 1, 2, 3, 4, 5, 10].map((n) => ({
          s: String(n),
          v: y.map(() => n),
          cost: 1,
        })),
      ),
  ];
  const seen = new Set(layers[0].map((e) => String(e.v)));
  let tried = 0;
  const goal = String(y);
  function found(e) {
    return {
      source: "def solve(" + names.join(", ") + "):\n    return " + e.s + "\n",
      tried,
      priority,
    };
  }
  for (const e of layers[0]) if (String(e.v) === goal) return found(e);
  for (let depth = 1; depth <= 4; depth++) {
    const current = new Map();
    let hit;
    for (const { i, op, p } of priority) {
      const unary = i > 6;
      for (let l = 0; l < depth; l++) {
        if (unary && l !== depth - 1) continue;
        for (const a of layers[l])
          for (const b of unary ? [null] : layers[depth - 1 - l]) {
            if ([0, 2, 5, 6].includes(i) && a.s > b.s) continue;
            if (tried++ >= 240000) return hit ? found(hit) : null;
            const v = [];
            for (let k = 0; k < y.length; k++) {
              let x = a.v[k],
                z = b?.v[k];
              const u =
                i === 0
                  ? x + z
                  : i === 1
                    ? x - z
                    : i === 2
                      ? x * z
                      : i === 3
                        ? Math.floor(x / z)
                        : i === 4
                          ? x - Math.floor(x / z) * z
                          : i === 5
                            ? Math.min(x, z)
                            : i === 6
                              ? Math.max(x, z)
                              : i === 7
                                ? Math.abs(x)
                                : x * x;
              if (!Number.isSafeInteger(u) || Math.abs(u) > 1e9) break;
              v.push(u);
            }
            if (v.length !== y.length) continue;
            const key = String(v);
            if (seen.has(key)) continue;
            const cost = a.cost + (b?.cost ?? 0) + 0.2 - Math.log(p + 0.015);
            if ((current.get(key)?.cost ?? Infinity) <= cost) continue;
            const s =
              i === 7
                ? "abs(" + a.s + ")"
                : i === 8
                  ? "(" + a.s + " ** 2)"
                  : i === 5 || i === 6
                    ? op + "(" + a.s + ", " + b.s + ")"
                    : "(" + a.s + " " + op + " " + b.s + ")";
            const entry = { s, v, cost };
            if (key === goal) hit = entry;
            current.set(key, entry);
          }
      }
    }
    if (hit) return found(hit);
    const layer = Array.from(current.values())
      .sort((a, b) => a.cost - b.cost)
      .slice(0, 340);
    layers.push(layer);
    for (const e of layer) seen.add(String(e.v));
  }
  return null;
}
if (typeof module !== "undefined")
  module.exports = { synthesize, parseExamples };
