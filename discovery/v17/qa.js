/* English WordPiece and CPU inference for the exported two-layer BERT model.
   No web service, external JS library or generated answer table. */
"use strict";
function makeReader(pack) {
  const W = {},
    D = 128;
  if (
    pack.config.hidden_size !== D ||
    pack.config.num_hidden_layers !== 2 ||
    pack.config.num_attention_heads !== 2
  )
    throw Error("Unexpected reader layout");
  const vocab = new Map(pack.vocab.map((s, i) => [s, i]));
  for (const [name, p] of Object.entries(pack.weights)) {
    if (Array.isArray(p)) {
      W[name] = Float32Array.from(p);
      continue;
    }
    const raw = atob(p.data),
      a = new Float32Array(raw.length);
    if (raw.length !== p.cols * p.scale.length)
      throw Error("Reader weight size mismatch");
    for (let i = 0; i < raw.length; i++)
      a[i] =
        ((raw.charCodeAt(i) << 24) >> 24) * p.scale[Math.floor(i / p.cols)];
    W[name] = a;
  }
  function tokenize(s, limit) {
    const out = [];
    for (const m of s.matchAll(/[\p{L}\p{M}\p{N}]+|[^\s\p{C}]/gu)) {
      const word = m[0]
        .toLowerCase()
        .normalize("NFD")
        .replace(/\p{Mn}/gu, "");
      const pieces = [];
      let a = 0;
      while (a < word.length && word.length <= 100) {
        let b = word.length,
          id;
        while (b > a) {
          id = vocab.get((a ? "##" : "") + word.slice(a, b));
          if (id !== undefined) break;
          b--;
        }
        if (b <= a) break;
        pieces.push({ id, start: m.index + a, end: m.index + b });
        a = b;
      }
      if (a < word.length)
        out.push({ id: 100, start: m.index, end: m.index + m[0].length });
      else out.push(...pieces);
      if (out.length >= limit) break;
    }
    return out.slice(0, limit);
  }
  function dense(x, n, layer, dim = D, width = D) {
    const w = W[layer + ".weight"],
      b = W[layer + ".bias"],
      z = new Float32Array(n * width);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < width; j++) {
        let y = b[j],
          p = i * dim,
          t = j * dim;
        for (let k = 0; k < dim; k++) y += x[p + k] * w[t + k];
        z[i * width + j] = y;
      }
    return z;
  }
  function normalize(x, layer, residual) {
    const w = W[layer + ".weight"],
      b = W[layer + ".bias"];
    for (let i = 0; i < x.length; i += D) {
      let mu = 0,
        v = 0;
      for (let j = i; j < i + D; j++) {
        if (residual) x[j] += residual[j];
        mu += x[j];
      }
      mu /= D;
      for (let j = i; j < i + D; j++) v += (x[j] - mu) ** 2;
      const inv = 1 / Math.sqrt(v / D + 1e-12);
      for (let j = 0; j < D; j++)
        x[i + j] = (x[i + j] - mu) * inv * w[j] + b[j];
    }
    return x;
  }
  function attention(x, n, layer) {
    const q = dense(x, n, layer + "query"),
      k = dense(x, n, layer + "key"),
      v = dense(x, n, layer + "value");
    const z = new Float32Array(n * D),
      weights = new Float64Array(n);
    for (let h = 0; h < D; h += 64)
      for (let a = 0; a < n; a++) {
        const p = a * D + h;
        let top = -Infinity,
          total = 0;
        for (let b = 0; b < n; b++) {
          let score = 0;
          const t = b * D + h;
          for (let j = 0; j < 64; j++) score += q[p + j] * k[t + j];
          weights[b] = score / 8;
          top = Math.max(top, weights[b]);
        }
        for (let b = 0; b < n; b++)
          total += weights[b] = Math.exp(weights[b] - top);
        for (let b = 0; b < n; b++) {
          const f = weights[b] / total,
            t = b * D + h;
          for (let j = 0; j < 64; j++) z[p + j] += f * v[t + j];
        }
      }
    return z;
  }
  function gelu(x) {
    // Approximate erf for the original BERT activation.
    const u = Math.abs(x) * Math.SQRT1_2,
      t = 1 / (1 + 0.3275911 * u);
    const r =
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
        t +
        0.254829592) *
      t;
    return 0.5 * x * (1 + Math.sign(x) * (1 - r * Math.exp(-u * u)));
  }
  return function read(question, line) {
    const q = tokenize(question, 46),
      cut = q.length + 2,
      doc = tokenize(line, 191 - cut);
    if (!doc.length) return { text: "", margin: -1e4 };
    const ids = [101, ...q.map((t) => t.id), 102, ...doc.map((t) => t.id), 102],
      n = ids.length;
    let x = new Float32Array(n * D);
    const emb = "bert.embeddings.",
      words = W[emb + "word_embeddings.weight"],
      pos = W[emb + "position_embeddings.weight"],
      type = W[emb + "token_type_embeddings.weight"];
    for (let i = 0; i < n; i++)
      for (let j = 0; j < D; j++)
        x[i * D + j] =
          words[ids[i] * D + j] + pos[i * D + j] + type[(i >= cut ? D : 0) + j];
    normalize(x, emb + "LayerNorm");
    for (let l = 0; l < 2; l++) {
      const p = "bert.encoder.layer." + l + ".";
      const att = attention(x, n, p + "attention.self.");
      x = normalize(
        dense(att, n, p + "attention.output.dense"),
        p + "attention.output.LayerNorm",
        x,
      );
      const z = dense(x, n, p + "intermediate.dense", D, 512);
      for (let j = 0; j < z.length; j++) z[j] = gelu(z[j]);
      x = normalize(
        dense(z, n, p + "output.dense", 512, D),
        p + "output.LayerNorm",
        x,
      );
    }
    const logits = dense(x, n, "qa_outputs", D, 2);
    let best = -Infinity,
      a = 0,
      b = 0;
    for (let i = 0; i < doc.length; i++)
      for (let j = i; j < Math.min(doc.length, i + 30); j++) {
        const score = logits[2 * (i + cut)] + logits[2 * (j + cut) + 1];
        if (score > best) {
          best = score;
          a = i;
          b = j;
        }
      }
    return {
      text: line.slice(doc[a].start, doc[b].end),
      start: doc[a].start,
      margin: best - logits[0] - logits[1],
    };
  };
}
if (typeof module !== "undefined") module.exports = makeReader;
