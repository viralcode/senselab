/* Same word model and passage networks in Node and a browser. No external APIs. */
(function (root) {
  "use strict";
  const V = 12288,
    D = 128,
    H = 192,
    F = 512,
    G = 128,
    N = (V - F) / G;
  const plain = (x) =>
    x
      .toLowerCase()
      .replaceAll("’", "'")
      .normalize("NFC")
      .match(/[\p{L}\p{M}]+(?:'[\p{L}\p{M}]+)*/gu) || [];
  function unpack(data) {
    let bytes;
    if (typeof Buffer !== "undefined") bytes = Uint8Array.from(Buffer.from(data, "base64"));
    else if (typeof Uint8Array.fromBase64 === "function") bytes = Uint8Array.fromBase64(data);
    else {
      const decoded = atob(data);
      bytes = new Uint8Array(decoded.length);
      for (let i = 0; i < decoded.length; i++) bytes[i] = decoded.charCodeAt(i);
    }
    const len = new DataView(bytes.buffer).getUint32(0, true);
    const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + len)));
    let start = 4 + len;
    for (const [name, kind, n] of meta.arrays) {
      const type = { f: Float32Array, h: Uint16Array, i: Uint32Array, b: Uint8Array }[kind];
      meta[name] = new type(bytes.buffer, start, n);
      start += n * type.BYTES_PER_ELEMENT;
    }
    if (start !== bytes.length || meta.vocab.length !== V) throw Error("Model file is incomplete");
    return meta;
  }
  function suffixArray(words) {
    const n = words.length;
    let a = new Int32Array(n),
      b = new Int32Array(n),
      m = 0;
    for (let i = 0; i < n; i++) if ((i & 63) !== 63 && words[i] && words[i + 1]) a[m++] = i;
    for (let j = 4; j >= 0; j--) {
      const counts = new Int32Array(V + 1);
      for (let i = 0; i < m; i++) {
        const p = a[i];
        counts[1 + ((p & 63) < j ? 0 : words[p - j])]++;
      }
      for (let w = 1; w <= V; w++) counts[w] += counts[w - 1];
      for (let i = 0; i < m; i++) {
        const p = a[i];
        b[counts[(p & 63) < j ? 0 : words[p - j]]++] = p;
      }
      const tmp = a;
      a = b;
      b = tmp;
    }
    return a.subarray(0, m);
  }
  function softmax(a, lo = 0, hi = a.length) {
    let max = -Infinity,
      total = 0;
    for (let i = lo; i < hi; i++) if (a[i] > max) max = a[i];
    for (let i = lo; i < hi; i++) total += a[i] = Math.exp(a[i] - max);
    for (let i = lo; i < hi; i++) a[i] /= total;
    return a;
  }
  function addMV(out, m, x, n = x.length, k = 0) {
    for (let i = 0; i < out.length; i++) {
      let t = 0;
      for (let j = 0; j < n; j++) t += m[k++] * x[j];
      out[i] += t;
    }
    return out;
  }
  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }
  function makeModel(data) {
    const m = unpack(data),
      T = m.train,
      idx = suffixArray(T);
    const lookup = new Map(m.vocab.map((w, i) => [w, i]));
    const bias = Float64Array.from(m["lstm.bias_ih_l0"], (b, i) => b + m["lstm.bias_hh_l0"][i]);
    function retrieve(ctx) {
      const end = ctx.length - 1;
      let lo = 0,
        hi = idx.length,
        set = [],
        depth = 0,
        total = 0;
      for (let j = 0; j < 5 && j <= end && ctx[end - j]; j++) {
        const token = ctx[end - j];
        let l = lo,
          r = hi;
        while (l < r) {
          const mid = (l + r) >>> 1,
            p = idx[mid];
          if (((p & 63) < j ? 0 : T[p - j]) < token) l = mid + 1;
          else r = mid;
        }
        lo = l;
        r = hi;
        while (l < r) {
          const mid = (l + r) >>> 1,
            p = idx[mid];
          if (((p & 63) < j ? 0 : T[p - j]) <= token) l = mid + 1;
          else r = mid;
        }
        hi = l;
        if (lo === hi) break;
        if (j === 0) continue;
        set = [];
        total = hi - lo;
        depth = j + 1;
        const tries = Math.min(32, total);
        for (let s = 0; s < tries && set.length < 8; s++) {
          const p = idx[lo + Math.floor((s * total) / tries)];
          if (!set.some((pos) => pos >> 6 === p >> 6)) set.push(p);
        }
      }
      if (!set.length) return [];
      const avg = new Float64Array(4);
      const nets = set.map((p) => {
        const token = T[p + 1],
          owner = p >> 6,
          row = m.rows[owner];
        let overlap = 0;
        for (let a = depth; a < depth + 8 && a <= end; a++) {
          const v = ctx[end - a];
          if (v < 50) continue;
          for (let b = depth; b < depth + 8 && b <= (p & 63); b++)
            if (T[p - b] === v) {
              overlap++;
              break;
            }
        }
        const same = set.filter((pos) => T[pos + 1] === token).length;
        const f = [
          100,
          (depth - 2) * 33,
          Math.min(100, Math.floor(Math.log1p(total) * 10)),
          Math.floor((same * 100) / set.length),
          Math.floor(Math.log1p(token) * 10),
          Math.min(100, overlap * 25),
          Math.floor(Math.log1p(ctx[end]) * 10),
        ];
        const h = [];
        for (let r = 0; r < 4; r++) {
          let a = 0;
          for (let j = 0; j < 7; j++) a += f[j] * m.experts[owner * 32 + 7 * r + j] * 0.01;
          h.push(Math.tanh(a));
          avg[r] += h[r] / set.length;
        }
        return {
          p,
          row,
          owner,
          source: m.titles[m.groups[owner]],
          token,
          word: m.vocab[token],
          depth,
          h,
        };
      });
      for (const n of nets) {
        let s = m.bias[0];
        for (let j = 0; j < 4; j++)
          s += (0.65 * n.h[j] + 0.35 * avg[j]) * m.experts[n.owner * 32 + 28 + j];
        n.mass = Math.exp(Math.max(-10, Math.min(6, s))) / nets.length;
      }
      return nets;
    }
    // A training window may span many verses. Block any new nine-token match
    // against a single indexed training window in either decoding mode.
    function copyGuard(ctx) {
      const banned = new Set();
      if (ctx.length < 8 || ctx.slice(-8).includes(0)) return banned;
      let lo = 0,
        hi = idx.length;
      for (let j = 0; j < 5 && lo < hi; j++) {
        const token = ctx.at(-j - 1);
        let l = lo,
          r = hi;
        while (l < r) {
          const mid = (l + r) >>> 1,
            p = idx[mid];
          if (((p & 63) < j ? 0 : T[p - j]) < token) l = mid + 1;
          else r = mid;
        }
        lo = l;
        r = hi;
        while (l < r) {
          const mid = (l + r) >>> 1,
            p = idx[mid];
          if (((p & 63) < j ? 0 : T[p - j]) <= token) l = mid + 1;
          else r = mid;
        }
        hi = l;
      }
      for (let i = lo; i < hi; i++) {
        const k = idx[i];
        if (
          (k & 63) >= 7 &&
          T[k - 5] === ctx.at(-6) &&
          T[k - 6] === ctx.at(-7) &&
          T[k - 7] === ctx.at(-8)
        )
          banned.add(T[k + 1]);
      }
      return banned;
    }
    function state(text) {
      const h = new Float64Array(H),
        c = new Float64Array(H),
        ctx = [];
      function feed(id) {
        const z = bias.slice();
        addMV(z, m["lstm.weight_ih_l0"], m["emb.weight"].subarray(id * D, id * D + D));
        addMV(z, m["lstm.weight_hh_l0"], h);
        for (let i = 0; i < H; i++) {
          c[i] = sigmoid(z[H + i]) * c[i] + sigmoid(z[i]) * Math.tanh(z[2 * H + i]);
          h[i] = sigmoid(z[3 * H + i]) * Math.tanh(c[i]);
        }
        ctx.push(id);
      }
      function next(memory = true) {
        const head = softmax(addMV(Float64Array.from(m["head.bias"]), m["head.weight"], h));
        const z = addMV(Float64Array.from(m["proj.bias"]), m["proj.weight"], h);
        const p = new Float64Array(V);
        p.set(head.subarray(0, F));
        const tail = p.subarray(F);
        tail.set(m["bias.tail"]);
        addMV(tail, m.tail, z);
        for (let i = 0; i < N; i++) {
          softmax(tail, i * G, (i + 1) * G);
          for (let j = i * G; j < (i + 1) * G; j++) tail[j] *= head[F + i];
        }
        const base = p.slice();
        const peers = memory ? retrieve(ctx) : [];
        let mass = 0;
        for (const n of peers) {
          p[n.token] += n.mass;
          mass += n.mass;
        }
        for (let i = 0; i < V; i++) p[i] /= 1 + mass;
        return { base, p, peers, share: mass / (1 + mass), banned: copyGuard(ctx) };
      }
      const input = plain(text).slice(-63);
      if (!input.length) throw Error("Enter a few English words to start.");
      for (const word of input) feed(lookup.get(word) || 0);
      return { ctx, feed, next, unknown: ctx.filter((k) => !k).length };
    }
    return { state, vocab: m.vocab, count: m.rows.length };
  }
  function rng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  function sample(p, ctx, temp, rand, banned = new Set()) {
    const repeats = new Set(),
      recent = new Set(ctx.slice(-14));
    for (let i = 2; i < ctx.length; i++)
      if (ctx[i - 2] === ctx.at(-2) && ctx[i - 1] === ctx.at(-1)) repeats.add(ctx[i]);
    const ids = [],
      scores = [];
    // Disallow unknowns and repeated trigrams. Downweight repeated content words.
    for (let i = 1; i < p.length; i++) {
      if (banned.has(i) || repeats.has(i) || i === ctx.at(-1)) continue;
      const v = p[i] * (i > 45 && recent.has(i) ? 0.38 : 1);
      if (ids.length === 32 && v <= scores[31]) continue;
      let k = ids.length;
      while (k && v > scores[k - 1]) k--;
      ids.splice(k, 0, i);
      scores.splice(k, 0, v);
      if (ids.length > 32) {
        ids.pop();
        scores.pop();
      }
    }
    if (!ids.length) throw Error("No available next word.");
    if (temp === 0) return ids[0];
    const weights = scores.map((v) => Math.pow(v, 1 / temp));
    let r = rand() * weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < weights.length; i++) if ((r -= weights[i]) <= 0) return ids[i];
    return ids.at(-1);
  }
  const api = { makeModel, sample, rng, plain };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.SenseLab = api;
})(typeof window === "undefined" ? {} : window);
