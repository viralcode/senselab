"use strict";
// Deterministic multi-level modularity optimization on a symmetric weighted graph.
// Contributions from each endpoint add. All masses are sums of directed weights.
function communities(edges, n) {
  let links = Array.from({ length: n }, () => new Map()),
    mapping = Array.from({ length: n }, (_, i) => i);
  function add(rows, i, j, v) {
    rows[i].set(j, (rows[i].get(j) || 0) + v);
  }
  for (const [i, j, s] of edges)
    if (i !== j && s > 0.2) {
      const w = (s - 0.2) ** 2;
      add(links, i, j, w);
      add(links, j, i, w);
    }
  for (let level = 0; level < 16; level++) {
    const m = links.length,
      group = Array.from({ length: m }, (_, i) => i);
    const degree = links.map((e) =>
      Array.from(e.values()).reduce((a, b) => a + b, 0),
    );
    const mass = degree.slice(),
      total = degree.reduce((a, b) => a + b, 0);
    if (!total) break;
    for (let round = 0; round < 25; round++) {
      let changes = 0;
      for (let step = 0; step < m; step++) {
        const i = round % 2 ? m - 1 - step : step,
          old = group[i],
          weights = new Map();
        for (const [j, w] of links[i])
          if (i !== j) weights.set(group[j], (weights.get(group[j]) || 0) + w);
        mass[old] -= degree[i];
        const gain = (g) =>
          (weights.get(g) || 0) - (degree[i] * mass[g]) / total;
        let best = old,
          value = gain(old);
        for (const g of weights.keys()) {
          let q = gain(g);
          if (q > value + 1e-12) {
            best = g;
            value = q;
          }
        }
        mass[best] += degree[i];
        group[i] = best;
        if (best !== old) changes++;
      }
      if (!changes) break;
    }
    const idx = new Map();
    for (let g of group) if (!idx.has(g)) idx.set(g, idx.size);
    if (idx.size === m) break;
    const ids = group.map((g) => idx.get(g));
    mapping = mapping.map((i) => ids[i]);
    const reduced = Array.from({ length: idx.size }, () => new Map());
    for (let i = 0; i < m; i++)
      for (let [j, w] of links[i]) add(reduced, ids[i], ids[j], w);
    links = reduced;
  }
  return mapping;
}
if (typeof module !== "undefined") module.exports = communities;
