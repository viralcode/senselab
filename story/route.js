"use strict";
function makeRouter(meta, keys, futures) {
  const { lut, weight, vec, words } = meta,
    n = keys.length / 4;
  function topics(ids, start, stop, count) {
    const bag = new Map();
    for (let t = start; t < stop && t < ids.length; t++) {
      const w = lut[ids[t]];
      if (w) bag.set(w, (bag.get(w) || 0) + 1);
    }
    const score = (w) => weight[w] * (1 + 0.75 * Math.log(bag.get(w)));
    return [...bag.keys()]
      .sort((a, b) => score(b) - score(a) || a - b)
      .slice(0, count);
  }
  function project(a, off, out, at) {
    let sum = 0;
    for (let j = 0; j < 32; j++) {
      let s = 0;
      for (let i = 0; i < 4; i++) s += vec[32 * a[off + i] + j];
      out[at + j] = s;
      sum += s * s;
    }
    const inv = 1 / Math.sqrt(sum + 1e-8);
    for (let j = 0; j < 32; j++) out[at + j] *= inv;
  }
  const postings = words.map(() => []),
    bank = new Float32Array(32 * n);
  for (let r = 0; r < n; r++) {
    project(keys, 4 * r, bank, 32 * r);
    for (let j = 0; j < 4; j++) {
      let w = keys[4 * r + j];
      if (w) postings[w].push(r);
    }
  }
  const mark = new Uint32Array(n);
  let step = 0;
  function route(q, exclude = -1) {
    const h = new Float32Array(32),
      best = new Int32Array(8).fill(-1),
      value = new Float64Array(8).fill(-Infinity);
    project(q, 0, h, 0);
    step++;
    function consider(r) {
      if (r === exclude || mark[r] === step || !keys[4 * r]) return;
      mark[r] = step;
      let sim = 0,
        common = 0;
      for (let j = 0; j < 32; j++) sim += h[j] * bank[r * 32 + j];
      for (let j = 0; j < 4; j++) {
        let w = keys[4 * r + j];
        if (w && q.includes(w)) common++;
      }
      const s = sim + 0.33 * common;
      if (s <= value[7]) return;
      let k = 7;
      while (k > 0 && value[k - 1] < s) {
        best[k] = best[k - 1];
        value[k] = value[k - 1];
        k--;
      }
      best[k] = r;
      value[k] = s;
    }
    for (let w of q) {
      if (!w) continue;
      const pool = postings[w],
        size = Math.min(pool.length, 128);
      for (let j = 0; j < size; j++)
        consider(pool[Math.floor((j * pool.length) / size)]);
    }
    for (let j = 0; j < 128; j++) consider(Math.floor((j * n) / 128));
    const votes = new Map();
    for (let r of best)
      for (let j = 0; j < 6; j++) {
        let w = futures[6 * r + j];
        if (w) votes.set(w, 1 + (votes.get(w) || 0));
      }
    const feats = [];
    best.forEach((r, i) => {
      let common = 0,
        hits = 0,
        agree = 0;
      for (let j = 0; j < 4; j++) {
        let w = keys[4 * r + j];
        if (w && q.includes(w)) common++;
      }
      for (let j = 0; j < 6; j++) {
        let w = futures[6 * r + j];
        if (w) {
          if (q.includes(w)) hits++;
          agree += votes.get(w) - 1;
        }
      }
      feats.push(value[i] - 0.33 * common, common / 2, hits / 2, agree / 12);
    });
    return { best, feats, h };
  }
  return { topics, route };
}
if (typeof module !== "undefined") module.exports = makeRouter;
