"use strict";
const encodeContext = (() => {
  const dim = 16384,
    limit = 64,
    degree = 5;
  function hash(s) {
    let h = 2166136261;
    for (let j = 0; j < s.length; j++)
      h = Math.imul(h ^ s.charCodeAt(j), 16777619);
    h ^= h >>> 16;
    return 1 + ((h >>> 0) % (dim - 1));
  }
  // The same feature extractor handles masked Wikipedia contexts and new user examples.
  function features(text) {
    const tokens =
      text
        .toLowerCase()
        .match(
          /@first@|@second@|[a-z\u00c0-\u024f]+(?:['-][a-z]+)*|[0-9]+|[,():;]/g,
        ) || [];
    const h = tokens.indexOf("@first@"),
      t = tokens.indexOf("@second@");
    if (h < 0 || t < 0 || t === h)
      throw Error("Two distinct entity spans are required.");
    const a = Math.min(h, t),
      b = Math.max(h, t);
    const between = tokens.slice(a + 1, b),
      left = tokens.slice(Math.max(a - 6, 0), a),
      right = tokens.slice(b + 1, b + 7);
    const direction = h < t ? ">" : "<";
    const bag = new Map();
    function add(s, w) {
      let k = hash(s);
      bag.set(k, Math.max(bag.get(k) || 0, w));
    }
    add("order" + direction, 0.45);
    add(direction + "len" + Math.min(b - a, 9), 0.4);
    function region(list, zone) {
      let prev = "";
      list.forEach((w, j) => {
        if (/^[0-9]/.test(w)) w = "0";
        const dist =
          zone === "M"
            ? Math.min(j, list.length - 1 - j)
            : zone === "L"
              ? list.length - 1 - j
              : j;
        const scale = (zone === "M" ? 1 : 0.64) / (1 + 0.135 * dist);
        const v = scale * (w.length <= 2 ? 0.73 : 1);
        add("W" + w, v);
        add(zone + w, v * 0.9);
        if (zone === "M") add(direction + w, v * 0.72);
        if (w.length >= 5) {
          add("p" + w.slice(0, 4), v * 0.57);
          add("s" + w.slice(-3), v * 0.36);
        }
        if (prev) add("B" + prev + "_" + w, v * 0.86);
        if (dist === 0)
          add("edge" + zone + (j === 0 ? "a" : "b") + w, v * 0.66);
        prev = w;
      });
    }
    region(left, "L");
    region(between, "M");
    region(right, "R");
    return [...bag].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, limit);
  }
  function fit(rows) {
    const df = new Uint32Array(dim);
    for (const row of rows) for (const [id] of row) df[id]++;
    return Float32Array.from(df, (n) =>
      Math.min(
        2.3,
        Math.sqrt(Math.log(1 + rows.length / (5 + n)) * 0.6 + 0.12),
      ),
    );
  }
  function scale(rows, idf) {
    return rows.map((row) => {
      let pairs = row.map(([k, w]) => [k, w * idf[k]]);
      let norm = Math.sqrt(pairs.reduce((n, [, v]) => n + v * v, 0));
      return pairs.map(([k, w]) => [k, Math.fround(w / norm)]);
    });
  }
  function lexical(rows, cap = 384) {
    const n = rows.length,
      post = new Map(),
      index = new Uint32Array(n * degree),
      score = new Float32Array(n * degree);
    const scratch = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      for (const [k, w] of rows[i]) {
        if (!post.has(k)) post.set(k, []);
        post.get(k).push(i, w);
      }
    }
    for (let i = 0; i < n; i++) {
      let touched = [];
      for (const [k, w] of rows[i]) {
        const pool = post.get(k);
        if (pool.length > cap * 2) continue;
        for (let z = 0; z < pool.length; z += 2) {
          let j = pool[z];
          if (j === i) continue;
          if (!scratch[j]) touched.push(j);
          scratch[j] += w * pool[z + 1];
        }
      }
      let off = i * degree;
      index.fill(i, off, off + degree);
      for (const j of touched) {
        let s = scratch[j];
        scratch[j] = 0;
        if (s <= score[off + degree - 1]) continue;
        let u = off + degree - 1;
        while (u > off && score[u - 1] < s) {
          index[u] = index[u - 1];
          score[u] = score[u - 1];
          u--;
        }
        index[u] = j;
        score[u] = s;
      }
    }
    return { index, score };
  }
  return { features, fit, scale, lexical, limit, dim, degree };
})();
if (typeof module !== "undefined") module.exports = encodeContext;
