"use strict";
// Inference for span.py. Keep joint start scores and the conditional end distributions separate.
function pointerModel(features, packed) {
  const p = Object.fromEntries(
    Object.entries(packed).map(([k, [_, s]]) => [
      k,
      new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer),
    ]),
  );
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  function affine(name, h) {
    const b = p[name + ".bias"],
      w = p[name + ".weight"];
    return b.map((v, i) => {
      for (let k = 0; k < h.length; k++) v += h[k] * w[i * h.length + k];
      return v;
    });
  }
  function encode(words) {
    let states = features(words).map((ids) =>
      Float32Array.from(
        range(48),
        (k) => ids.reduce((s, i) => s + p["emb.weight"][i * 48 + k], 0) * 0.35,
      ),
    );
    for (let [l, d] of [1, 1, 2, 3].entries()) {
      const w = p["conv." + l + ".weight"],
        b = p["conv." + l + ".bias"],
        g = p["norm." + l + ".weight"],
        beta = p["norm." + l + ".bias"];
      states = states.map((h, i) => {
        const y = h.map((v, j) => {
          let sum = b[j];
          for (let r = 0; r < 5; r++) {
            const x = states[i + (r - 2) * d];
            if (!x) continue;
            for (let k = 0, q = j * 240 + r; k < 48; k++, q += 5)
              sum += x[k] * w[q];
          }
          return v + Math.max(0, sum);
        });
        const m = y.reduce((a, v) => a + v, 0) / 48,
          sd = Math.sqrt(y.reduce((a, v) => a + (v - m) ** 2, 0) / 48 + 1e-5);
        return y.map((v, j) => (g[j] * (v - m)) / sd + beta[j]);
      });
    }
    return states.map((h) => {
      const route = affine("route", h),
        [a, b] = range(4).sort((i, j) => route[j] - route[i]),
        alpha = 1 / (1 + Math.exp(route[b] - route[a]));
      const e = affine("experts", h),
        s = affine("shared", h);
      return affine("out", [
        ...h,
        ...s.map((v) => Math.max(0, v)),
        ...range(16).map(
          (i) =>
            alpha * Math.max(0, e[16 * a + i]) +
            (1 - alpha) * Math.max(0, e[16 * b + i]),
        ),
      ]);
    });
  }
  function rank(words, k = 5) {
    const n = words.length;
    if (n < 2 || n > 36)
      throw Error("Use 2 to 36 tokens or mark the names with brackets.");
    const y = encode(words),
      ids = range(n);
    function score(r, a, b) {
      let dot = 0;
      for (let i = 9 + 16 * r; i < 25 + 16 * r; i++)
        dot += y[a][i] * y[b][i + 48];
      return dot * 0.25 + p.dist[71 * r + 35 + b - a];
    }
    function ends(r, i) {
      const list = ids
        .slice(i)
        .map((j) => ({ j, v: y[j][2 * r - 1] + score(r, i, j) }))
        .sort((a, b) => b.v - a.v);
      const z =
        list[0].v +
        Math.log(list.reduce((s, o) => s + Math.exp(o.v - list[0].v), 0));
      return list.map(({ j, v }) => ({ j, v: v - z }));
    }
    const left = ids.map((i) => ends(1, i)),
      right = ids.map((i) => ends(2, i)),
      starts = [];
    for (let a of ids)
      for (let c of ids)
        if (a !== c)
          starts.push({ a, c, v: y[a][0] + y[c][2] + score(0, a, c) });
    starts.sort((a, b) => b.v - a.v);
    const best = [];
    for (let { a, c, v } of starts) {
      if (best.length === k && v < best[k - 1].score) break;
      for (let b of left[a]) {
        if (a < c && b.j >= c) continue;
        if (best.length === k && v + b.v < best[k - 1].score) break;
        for (let d of right[c]) {
          if (c < a && d.j >= a) continue;
          const value = v + b.v + d.v;
          if (best.length === k && value < best[k - 1].score) break;
          best.push({
            spans: [
              [a, b.j],
              [c, d.j],
            ],
            score: value,
          });
          best.sort((x, y) => y.score - x.score);
          if (best.length > k) best.pop();
        }
      }
    }
    return best.map(({ spans, score }) => {
      const tokens = words.slice(),
        names = spans.map(([a, b], i) => {
          tokens.fill("", a, b + 1);
          tokens[a] = i ? "@second@" : "@first@";
          return words.slice(a, b + 1).join(" ");
        });
      return { spans, names, text: tokens.join(" "), score };
    });
  }
  return { rank, encode };
}
if (typeof module !== "undefined") module.exports = pointerModel;
