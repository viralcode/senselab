// The guide scores possible operations. Only an exact fit can be returned.
function discovery(guide, g) {
  const w = guide.params;
  const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
  const layer = (name, z) =>
    w[name + ".weight"].map((row, i) => dot(z, row) + w[name + ".bias"][i]);
  const relu = (x) => Math.max(0, x);
  const avg = (rows) =>
    rows[0].map((_, j) => rows.reduce((s, v) => s + v[j], 0) / rows.length);
  function predict(rows) {
    const v = rows.map(([xs, y]) =>
        layer("input", g.features(xs, y)).map(relu),
      ),
      n = v.length;
    const total = avg(v).map((x) => x * n);
    const h = avg(
      v.map((a) =>
        layer(
          "middle",
          a.map((x, j) => x + (0.35 * (total[j] - x)) / (n - 1)),
        ).map(relu),
      ),
    );
    const z = layer("head", h);
    return z.map(
      (x, i) => x + z.reduce((s, t, j) => s + Math.tanh(t) * w.gate[j][i], 0),
    );
  }
  function parse(text, minimum = 2) {
    const rows = [],
      seen = new Map();
    for (const line of text.trim().split(/\n/)) {
      if (!line.trim()) continue;
      const match = line
        .trim()
        .match(/^\[([\d,\s-]*)\]\s*(?:=>|->|→|=)\s*(-?\d+)$/);
      if (!match) throw Error("Use one example per line, like [3, -1, 4] → 6.");
      const tokens = match[1].trim()
        ? match[1].split(",").map((s) => s.trim())
        : [];
      const xs = tokens.map(Number),
        y = Number(match[2]);
      if (
        tokens.some((t) => !/^-?\d+$/.test(t)) ||
        xs.length > 20 ||
        xs.some((x) => Math.abs(x) > 100) ||
        Math.abs(y) > 1e12
      )
        throw Error(
          "Use up to 20 integers from −100 to 100 per list and an integer result within ±10¹².",
        );
      const k = JSON.stringify(xs);
      if (seen.has(k)) {
        if (seen.get(k) !== y)
          throw Error("Conflicting outputs for " + k + ". Check the examples.");
        continue;
      }
      seen.set(k, y);
      rows.push([xs, y]);
    }
    if (rows.length < minimum || rows.length > 16)
      throw Error("Use 2 to 16 different input lists.");
    return rows;
  }
  function search(rows, guided = true, compare = false) {
    const logits = predict(rows);
    const memo = new Map();
    function prior(mask) {
      if (!memo.has(mask))
        memo.set(
          mask,
          logits.reduce(
            (v, x, i) =>
              v + (mask & (1 << i) ? Math.max(-4, Math.min(4, x)) : 0),
            0,
          ),
        );
      return memo.get(mask);
    }
    const catalog = g.build();
    const matches = [];
    const score = (e, peak) =>
      guided
        ? prior(e.mask | (peak ? 32768 : 0)) * 0.48 - e.size - (peak ? 0.5 : 0)
        : -e.size - (peak ? 0.5 : 0);
    let serial = 0;
    for (const e of catalog) {
      for (const peak of [false, true]) {
        ++serial;
        if (!rows.every(([xs, y]) => g.execute(e, xs, peak) === y)) continue;
        matches.push({ e, peak, score: score(e, peak), serial });
      }
    }
    matches.sort((a, b) => b.score - a.score);
    if (!matches.length) return { total: serial, matches: 0 };
    const top = matches[0];
    let rank = 1;
    if (compare) {
      let index = 0;
      for (const e of catalog)
        for (const peak of [false, true]) {
          ++index;
          const x = score(e, peak);
          if (x > top.score || (x === top.score && index < top.serial)) rank++;
        }
    }
    const probes = [
      [],
      [0],
      [1],
      [-1],
      [2],
      [1, 2],
      [2, -1],
      [-3, -1],
      [1, -2, 3],
      [2, 0, 2],
      [3, 1, -4, 2],
      [2, 2, 2, 2],
      [-3, -1, -4, 0, 2],
      [4, -2, 1, 2, 3, -2, 1],
    ];
    let seed = 9912;
    for (let i = 0; i < 42; i++)
      probes.push(
        Array.from({ length: 3 + (i % 8) }, () => {
          seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
          return ((seed >>> 8) % 11) - 5;
        }),
      );
    let challenge = null;
    for (const m of matches.slice(1, 201)) {
      for (const xs of probes) {
        const a = g.execute(top.e, xs, top.peak),
          b = g.execute(m.e, xs, m.peak);
        if (a !== null && b !== null && a !== b) {
          challenge = { xs, a, b, alternative: g.python(m.e, m.peak) };
          break;
        }
      }
      if (challenge) break;
    }
    return {
      total: serial,
      matches: matches.length,
      rank: compare ? rank : null,
      source: g.python(top.e, top.peak),
      challenge,
      topTags: guide.meta.tags
        .map((tag, i) => [tag, logits[i]])
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
        .map((pair) => pair[0]),
      trace: (xs) => {
        const t = [];
        const y = g.execute(top.e, xs, top.peak, t);
        return { t, y };
      },
      run: (xs) => g.execute(top.e, xs, top.peak),
    };
  }
  return { parse, search };
}
if (typeof module !== "undefined") module.exports = discovery;
