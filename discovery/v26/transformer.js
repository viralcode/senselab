"use strict";
// Decode one position at a time with a key/value cache. Only weights,
// vocabulary and literal copy slots are shipped. There are no answer bodies.
function createTransformer(meta) {
  const { d, layers, context } = meta.config;
  const ids = new Map(meta.words.map((s, i) => [s, i]));
  const params = {};
  for (const [key, encoded] of Object.entries(meta.arrays)) {
    const data = atob(encoded);
    const bytes = new Uint8Array(data.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = data.charCodeAt(i);
    params[key] =
      key in meta.scales
        ? unpack(bytes, meta.scales[key])
        : new Float32Array(bytes.buffer);
  }
  function unpack(bytes, scale) {
    const x = new Int8Array(bytes.buffer);
    const y = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) y[i] = x[i] * scale;
    return y;
  }
  const lex = (s) =>
    s.match(
      /\n *| ?(?:@[123]@|[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|==|!=|<=|>=|\*\*|\/\/|\+=|-=|[^\s])|\s/gu,
    ) || [];
  const bytes = new TextEncoder();
  function encode(s) {
    return lex(s).flatMap((w) =>
      ids.has(w) ? [ids.get(w)] : Array.from(bytes.encode(w), (x) => x + 8),
    );
  }
  function linear(x, name, relu = false) {
    const a = params[name + ".weight"],
      bias = params[name + ".bias"],
      n = x.length,
      y = new Float64Array(a.length / n);
    for (let j = 0; j < y.length; j++) {
      let sum = bias?.[j] || 0;
      const k = j * n;
      for (let i = 0; i < n; i += 4)
        sum +=
          x[i] * a[k + i] +
          x[i + 1] * a[k + i + 1] +
          x[i + 2] * a[k + i + 2] +
          x[i + 3] * a[k + i + 3];
      y[j] = relu ? Math.max(0, sum) : sum;
    }
    return y;
  }
  function norm(x, name) {
    const mean = x.reduce((s, v) => s + v, 0) / d;
    const std = Math.sqrt(
      x.reduce((s, v) => s + (v - mean) ** 2, 0) / d + 1e-5,
    );
    const scale = params[name + ".weight"],
      bias = params[name + ".bias"];
    return x.map((v, i) => ((v - mean) / std) * scale[i] + bias[i]);
  }
  function softmax(x) {
    let max = -Infinity;
    for (const t of x) max = Math.max(t, max);
    const exp = x.map((v) => Math.exp(v - max)),
      sum = exp.reduce((s, v) => s + v, 0);
    return exp.map((v) => v / sum);
  }
  const mixing = Array.from({ length: layers }, (_, l) =>
    Array.from({ length: 4 }, (_, j) => {
      const p = params["blocks." + l + ".links"];
      return softmax(
        p.slice(j * 4, j * 4 + 4).map((v, k) => v - (j === k ? 4 : 0)),
      );
    }),
  );
  function next(id, t, cache, show) {
    const x = Float64Array.from(
      params["token.weight"].subarray(d * id, d * (id + 1)),
      (v, i) => v + params["pos.weight"][d * t + i],
    );
    for (let l = 0; l < layers; l++) {
      const name = "blocks." + l + ".",
        kv = cache[l];
      const qkv = linear(norm(x, name + "norm1"), name + "qkv");
      kv.push(qkv);
      const out = new Float64Array(d);
      for (let offset = 0; offset < d; offset += 32) {
        const scores = new Float64Array(kv.length);
        for (let j = 0; j < kv.length; j++) {
          let dot = 0;
          for (let i = offset; i < offset + 32; i++)
            dot += qkv[i] * kv[j][d + i];
          scores[j] = dot / Math.sqrt(32);
        }
        const weights = softmax(scores);
        for (let j = 0; j < kv.length; j++)
          for (let i = offset; i < offset + 32; i++)
            out[i] += weights[j] * kv[j][2 * d + i];
      }
      const proj = linear(out, name + "proj");
      for (let i = 0; i < d; i++) x[i] += proj[i];
      const h = norm(x, name + "norm2"),
        groups = linear(h, name + "up", true);
      const gates = softmax(linear(h, name + "route"));
      const combined = new Float64Array(4 * d);
      for (let j = 0; j < 4; j++) {
        const mix = mixing[l][j];
        for (let i = 0; i < d; i++) {
          let peer = 0;
          for (let k = 0; k < 4; k++) peer += mix[k] * groups[k * d + i];
          combined[j * d + i] = 4 * gates[j] * (groups[j * d + i] + 0.5 * peer);
        }
      }
      const delta = linear(combined, name + "down");
      for (let i = 0; i < d; i++) x[i] += delta[i];
      for (let j = 0; j < (meta.config.branches || 0); j++) {
        const branch = name + "branches." + j + ".";
        const gate = 1 / (1 + Math.exp(-linear(h, branch + "gate")[0]));
        const extra = linear(
          linear(
            h.map((v, i) => v + delta[i]),
            branch + "read",
            true,
          ),
          branch + "write",
        );
        for (let i = 0; i < d; i++) x[i] += gate * extra[i];
      }
    }
    if (show) return softmax(linear(norm(x, "norm"), "head"));
  }
  function write(prompt, feedback = "", slot = undefined) {
    if (slot === undefined && /@[123]@/.test(prompt))
      throw Error("Reserved literal marker in prompt.");
    const values = slot == null ? [] : [slot];
    const q =
      slot !== undefined
        ? prompt
        : prompt.replace(/(?<![\w.])\d+(?:\.\d+)?(?!\w)/g, (n) => {
            values.push(n);
            return "@" + values.length + "@";
          });
    const seq = [1, ...encode(q + feedback), 2];
    if (values.length > 3 || seq.length > context - 12)
      throw Error("Shorten the request or use fewer numeric constants.");
    const cache = Array.from({ length: layers }, () => []);
    let t = 0;
    for (; t < seq.length - 1; t++) next(seq[t], t, cache, false);
    let id = 2,
      source = "",
      worst = 1,
      trace = [];
    const limit =
      slot === undefined ? context - 1 : Math.min(t + 64, context - 1);
    for (; t < limit; t++) {
      const probs = next(id, t, cache, true);
      id = probs.indexOf(Math.max(...probs));
      if (id === 3) return { source, worst, trace };
      if (id < 264) throw Error("The generated code was incomplete.");
      const raw = meta.words[id],
        tok = raw.replace(/@([123])@/g, (_, n) => {
          if (values[n - 1] === undefined) throw Error("A number was missing.");
          return values[n - 1];
        });
      source += tok;
      worst = Math.min(worst, probs[id]);
      trace.push({ tok, p: probs[id], copy: tok !== raw });
    }
    throw Error("No complete prediction within the context window.");
  }
  return { write, encode };
}
if (typeof module !== "undefined") module.exports = createTransformer;
