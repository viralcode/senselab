"use strict";
// Browser implementation of the per-experience update. Only numeric arrays enter fit.
function experiment(input) {
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const norm = (a) => Math.sqrt(dot(a, a)) || 1;
  const unit = (a) => {
    const n = norm(a);
    return a.map((v) => v / n);
  };
  const n = input.length,
    ids = Array.from({ length: n }, (_, i) => i);
  const center = input[0].map(
    (_, i) => input.reduce((s, v) => s + v[i], 0) / n,
  );
  function views(row) {
    const h = row.map((v, j) => v - center[j]);
    const a = unit(h.slice(0, 384)),
      b = unit(h.slice(384));
    return [a, b, Float64Array.from([...a, ...b], (v) => v * Math.SQRT1_2)];
  }
  const rows = input.map(views),
    x = rows.map((row) => row[2]);
  const cosine = (h) => h.map((a) => h.map((b) => dot(a, b)));
  const soft = (l) => {
    const m = Math.max(...l),
      t = l.map((v) => Math.exp(v - m)),
      s = t.reduce((a, b) => a + b);
    return t.map((v) => v / s);
  };
  function preferences(k) {
    return cosine(rows.map((row) => row[k])).map((s, i) => {
      let mean = s.reduce((t, v, j) => t + (j === i ? 0 : v), 0) / (n - 1);
      let sd = Math.max(
        0.04,
        Math.sqrt(
          s.reduce((t, v, j) => t + (j === i ? 0 : (v - mean) ** 2), 0) /
            (n - 1),
        ),
      );
      return soft(s.map((v, j) => (i === j ? -1e4 : (1.6 * (v - mean)) / sd)));
    });
  }
  const a = preferences(0),
    b = preferences(1);
  const p = ids.map((i) => {
    const g = ids.map((j) => (a[i][j] * b[i][j] * a[j][i] * b[j][i]) ** 0.25);
    const s = g.reduce((a, b) => a + b);
    return g.map((v) => v / s);
  });
  const smooth = x.map((vec, i) =>
    unit(
      vec.map(
        (v, d) =>
          0.75 * v + 0.25 * ids.reduce((s, j) => s + p[i][j] * x[j][d], 0),
      ),
    ),
  );
  const w = x.map((v) => v.map(() => 1)),
    bias = x.map((v) => v.map(() => 0));
  let z;
  for (let step = 0; step <= 5; step++) {
    const y = x.map((v, i) =>
      v.map((f, d) => Math.tanh(f * w[i][d] + bias[i][d])),
    );
    z = y.map(unit);
    if (step === 5) break;
    const err = cosine(z).map((row, i) =>
      soft(row.map((v, j) => (i === j ? -1e4 : v / 0.16))).map(
        (s, j) => (s - p[i][j]) / 0.16,
      ),
    );
    for (let i of ids) {
      const grad = z[i].map((_, d) =>
        ids.reduce((s, j) => s + (err[i][j] + err[j][i]) * z[j][d], 0),
      );
      const radial = dot(z[i], grad),
        len = norm(y[i]);
      for (let d = 0; d < grad.length; d++) {
        const g = ((grad[d] - z[i][d] * radial) * (1 - y[i][d] ** 2)) / len;
        w[i][d] -= 0.022 * (x[i][d] * g + 1.2 * (w[i][d] - 1));
        bias[i][d] -= 0.022 * (g + 1.2 * bias[i][d]);
      }
    }
  }
  const models = { fixed: x, smooth, reciprocal: z };
  const groups = Object.fromEntries(
    Object.entries(models).map(([k, v]) => [k, cluster(cosine(v))]),
  );
  function rank(q) {
    const h = views(q)[2];
    return Object.fromEntries(
      Object.entries(models).map(([k, v]) => [k, v.map((row) => dot(row, h))]),
    );
  }
  return { groups, rank };
}
function cluster(sim) {
  const pairs = [];
  for (let i = 0; i < sim.length; i++)
    for (let j = 0; j < i; j++) pairs.push(sim[i][j]);
  const mean = pairs.reduce((s, v) => s + v, 0) / pairs.length;
  const threshold =
    mean +
    0.65 *
      Math.sqrt(pairs.reduce((s, v) => s + (v - mean) ** 2, 0) / pairs.length);
  const parts = sim.map((_, i) => [i]);
  while (parts.length > 1) {
    let value = -Infinity,
      a,
      b;
    parts.forEach((x, i) =>
      parts.slice(0, i).forEach((y, j) => {
        const score =
          x.reduce((s, u) => s + y.reduce((t, v) => t + sim[u][v], 0), 0) /
          (x.length * y.length);
        if (score > value) {
          value = score;
          a = i;
          b = j;
        }
      }),
    );
    if (value < threshold) break;
    parts[b].push(...parts[a]);
    parts.splice(a, 1);
  }
  return parts;
}
if (typeof module !== "undefined") module.exports = experiment;
