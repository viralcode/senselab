"use strict";
function discoveryModel(
  cx,
  mentions,
  select,
  communities,
  encoder,
  tagger,
  hooks = {},
) {
  function unpack(obj) {
    return Object.fromEntries(
      Object.entries(obj).map(([k, [shape, data]]) => [
        k,
        new Float32Array(
          Uint8Array.from(atob(data), (s) => s.charCodeAt(0)).buffer,
        ),
      ]),
    );
  }
  const p = unpack(encoder),
    t = unpack(tagger),
    dim = 80;
  const dot = (a, b) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  };
  function affine(h, m, name, size) {
    const y = m[name + ".bias"].slice(),
      w = m[name + ".weight"];
    for (let i = 0, j = 0; i < y.length; i++) {
      let v = y[i];
      for (let k = 0; k < size; k++) v += w[j++] * h[k];
      y[i] = v;
    }
    return y;
  }
  function logits(words) {
    const ids = mentions(words),
      n = words.length;
    let h = Array.from({ length: n }, (_, i) => {
      const v = new Float32Array(40);
      for (let k = i * 5; k < i * 5 + 5; k++)
        for (let j = 0; j < 40; j++)
          v[j] += t["emb.weight"][ids[k] * 40 + j] * 0.35;
      return v;
    });
    for (let name of ["a", "b", "c"]) {
      let size = h[0].length,
        w = t[name + ".weight"],
        b = t[name + ".bias"];
      h = h.map((_, i) => {
        const v = new Float32Array(48);
        for (let j = 0; j < 48; j++) {
          let val = b[j];
          for (let pos = Math.max(i - 2, 0); pos < Math.min(n, i + 3); pos++) {
            let x = h[pos];
            let z = 5 * size * j + pos - i + 2;
            for (let k = 0; k < size; k++, z += 5) val += w[z] * x[k];
          }
          v[j] = Math.max(val, 0);
        }
        return v;
      });
    }
    let out = new Float32Array(n * 5);
    h.forEach((x, i) => out.set(affine(x, t, "out", 48), i * 5));
    return out;
  }
  function parse(line) {
    let pair = [...line.matchAll(/\[([^\[\]]+)\]/g)];
    if (pair.length || line.includes("[") || line.includes("]")) {
      if (
        pair.length !== 2 ||
        pair.some((p) => !p[1].trim()) ||
        line.replace(/\[[^\[\]]+\]/g, "").match(/[\[\]]/)
      )
        throw Error("Mark exactly two names with square brackets.");
      let idx = 0;
      return {
        text: line.replace(/\[[^\[\]]+\]/g, () =>
          idx++ ? " @second@ " : " @first@ ",
        ),
        names: pair.map((p) => p[1].trim()),
        manual: true,
      };
    }
    const w = line.match(/[\p{L}\p{N}]+|[^\p{L}\p{N}\s]/gu) || [];
    if (w.length < 3 || w.length > 72)
      throw Error("Use 3 to 72 tokens or mark a pair with brackets.");
    if (hooks.find) return { ...hooks.find(w), manual: false };
    return { ...select(w, logits(w)), manual: false };
  }
  function vectors(rows, links = true) {
    const { index, score } = cx.lexical(rows),
      D = cx.degree;
    const hidden = rows.map((r) => {
      let h = new Float32Array(dim);
      for (let [k, v] of r)
        for (let j = 0; j < dim; j++)
          h[j] += p["table.weight"][k * dim + j] * v;
      return h.map(Math.tanh);
    });
    const z = hidden.map((h, i) => {
      let v = h.slice();
      if (links) {
        let gate = affine(h, p, "gate", dim),
          den = 0.08;
        for (let j = i * D; j < i * D + D; j++) den += score[j] ** 2;
        for (let j = i * D; j < i * D + D; j++) {
          const peer = hidden[index[j]],
            scale = (0.6 * score[j] ** 2) / den;
          for (let k = 0; k < dim; k++)
            v[k] += (scale * (peer[k] - h[k])) / (1 + Math.exp(-gate[k]));
        }
      }
      let y = affine(v, p, "proj", dim),
        norm = Math.sqrt(dot(y, y)) || 1;
      return y.map((x) => x / norm);
    });
    if (hooks.transform && links)
      return { z: hooks.transform(z, index, score), index, score };
    return { z, index, score };
  }
  // A tiny, trainable diagonal tanh layer per expression. The graph supplies
  // positive pairs, without binary synonym labels or a fixed inventory of relations.
  function adapt(z, records, evidence, allow) {
    const nodes = new Map();
    for (const r of records) {
      if (!nodes.has(r.key))
        nodes.set(r.key, {
          key: r.key,
          ids: [],
          degree: 0,
          w: new Float64Array(dim).fill(1),
          b: new Float64Array(dim),
        });
      nodes.get(r.key).ids.push(r.i);
    }
    const list = [...nodes.values()],
      positives = [];
    for (let j = 0; j < list.length; j++)
      for (let k = 0; k < j; k++) {
        const a = list[j],
          b = list[k];
        let n = 0;
        for (const pair of evidence.get(a.key))
          if (evidence.get(b.key).has(pair)) n++;
        if (n >= 2 && allow(a.key, b.key)) {
          a.degree++;
          b.degree++;
          positives.push([a, b]);
        }
      }
    if (!positives.length) return z;
    const active = list.filter((node) => node.degree),
      y = z.slice();
    function forward() {
      for (let node of active) {
        node.mu = new Float64Array(dim);
        node.grad = new Float64Array(dim);
        for (let i of node.ids) {
          y[i] = z[i].map((x, k) => Math.tanh(node.w[k] * x + node.b[k]));
          for (let k = 0; k < dim; k++) node.mu[k] += y[i][k] / node.ids.length;
        }
      }
    }
    for (let step = 0; step < 24; step++) {
      forward();
      for (let [a, b] of positives)
        for (let k = 0; k < dim; k++) {
          const delta = a.mu[k] - b.mu[k];
          a.grad[k] += delta;
          b.grad[k] -= delta;
        }
      for (let node of active)
        for (let k = 0; k < dim; k++) {
          let dw = 0.015 * (node.w[k] - 1),
            db = 0.015 * node.b[k];
          for (let i of node.ids) {
            const delta = (node.grad[k] * (1 - y[i][k] ** 2)) / node.ids.length;
            dw += delta * z[i][k];
            db += delta;
          }
          node.w[k] -= (0.23 * dw) / node.degree;
          node.b[k] -= (0.23 * db) / node.degree;
        }
    }
    forward();
    for (const node of active)
      for (const i of node.ids) {
        const n = Math.sqrt(dot(y[i], y[i])) || 1;
        y[i] = y[i].map((x) => x / n);
      }
    return y;
  }
  function analyze(lines, { mode = "connected", repeat = true } = {}) {
    if (lines.length < 2 || lines.length > 180)
      throw Error("Use between 2 and 180 lines.");
    const records = lines.map((line, i) => {
      if (line.length > 600 || /@(first|second)@/i.test(line))
        throw Error(
          "Check the length or reserved markers on line " + (i + 1) + ".",
        );
      let parsed;
      try {
        parsed = parse(line);
      } catch (err) {
        throw Error("Line " + (i + 1) + ". " + err.message);
      }
      const text = parsed.text.toLowerCase().replace(/\s+/g, " ").trim(),
        relation = text.split(/@first@|@second@/)[1].trim();
      const key =
        (text.indexOf("@first@") < text.indexOf("@second@") ? ">" : "<") +
        relation;
      const phrase =
        relation || text.replace(/@first@|@second@/g, "…").slice(0, 58);
      return { ...parsed, line, key, phrase, i };
    });
    const rows = cx.scale(
      records.map((r) => cx.features(r.text)),
      p.idf,
    );
    const mapped = rows.map((r) => new Map(r)),
      { z } = vectors(rows, mode !== "cut");
    const evidence = new Map();
    for (const r of records) {
      if (!evidence.has(r.key)) evidence.set(r.key, new Set());
      evidence
        .get(r.key)
        .add(JSON.stringify(r.names.map((s) => s.toLowerCase())));
    }
    const learn = repeat && (mode === "connected" || mode === "hybrid");
    const policy = hooks.policy?.(records, evidence);
    const allow = policy?.allow || (() => true);
    const updated = learn ? adapt(z, records, evidence, allow) : z;
    const edges = [];
    for (const a of records) {
      let top = [];
      for (const b of records) {
        if (a.i === b.i) continue;
        let overlap = 0;
        for (let [id, v] of rows[a.i])
          overlap += v * (mapped[b.i].get(id) || 0);
        const before = dot(z[a.i], z[b.i]),
          neural = dot(updated[a.i], updated[b.i]);
        let affinity =
          mode === "hybrid"
            ? 0.5 * overlap + 0.5 * neural
            : mode === "lexical"
              ? overlap
              : neural;
        const ea = evidence.get(a.key),
          eb = evidence.get(b.key);
        let count = 0;
        if (a.key !== b.key) for (const pair of ea) if (eb.has(pair)) count++;
        const boosted = learn && count >= 2 && allow(a.key, b.key);
        top.push({ i: b.i, affinity, neural, before, overlap, count, boosted });
      }
      top.sort((x, y) => y.affinity - x.affinity || x.i - y.i);
      a.near = top.slice(0, 15);
      for (let b of a.near) edges.push([a.i, b.i, b.affinity]);
    }
    const labels = communities(edges, records.length);
    const groups = [];
    records.forEach((r, i) => {
      r.group = labels[i];
      (groups[r.group] ??= []).push(r);
    });
    return policy
      ? { groups, records, decisions: policy.decisions }
      : { groups, records };
  }
  return {
    vectors,
    analyze,
    parse,
    logits,
    features: (texts) => cx.scale(texts.map(cx.features), p.idf),
  };
}
if (typeof module !== "undefined") module.exports = discoveryModel;
