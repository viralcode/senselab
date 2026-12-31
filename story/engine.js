"use strict";
function storyModel(data, createRouter) {
  const { parts, ranks, meta } = data,
    N = 288,
    V = 4096;
  const f = (n) => new Float32Array(n);
  function unpack([a, b]) {
    const decode = ([type, shape, raw]) => {
      const u = Uint8Array.from(atob(raw), (x) => x.charCodeAt(0));
      return new { "<f4": Float32Array, "|i1": Int8Array, "<u2": Uint16Array }[
        type
      ](u.buffer);
    };
    let y = decode(a);
    if (!b) return y;
    let z = decode(b),
      out = f(y.length),
      k = y.length / z.length;
    for (let i = 0; i < y.length; i++) out[i] = z[Math.floor(i / k)] * y[i];
    return out;
  }
  const unpackSet = (obj) =>
    Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, unpack(v)]));
  const p = unpackSet(data.planner),
    net = unpackSet(data.decoder);
  const keys = unpack(data.keys),
    futures = unpack(data.futures);
  const router = createRouter(meta, keys, futures);
  const dict = new Map(parts.map((s, i) => [s, i]));
  function encode(text) {
    const s = text
      .normalize("NFKD")
      .replace(/[“”]/g, '"')
      .replace(/[‘’]/g, "'")
      .replace(/[—–]/g, "-")
      .replace(/\s+/g, " ")
      .replace(/[^ -~]/g, "")
      .trim();
    if (!s) throw Error("Enter an English story opening.");
    let ids = [1];
    for (let word of (" " + s).match(
      / ?[a-zA-Z]+| ?[0-9]| ?[^a-zA-Z0-9 ]| /g,
    )) {
      let a = [...word];
      while (a.length > 1) {
        let pos = -1,
          best = -2e9;
        for (let j = 0; j < a.length - 1; j++) {
          let r = ranks[dict.get(a[j] + a[j + 1])];
          if (r > best) {
            pos = j;
            best = r;
          }
        }
        if (pos < 0) break;
        a.splice(pos, 2, a[pos] + a[pos + 1]);
      }
      ids.push(...a.map((w) => dict.get(w)));
    }
    if (ids.length > 128)
      throw Error("Shorten your opening to 127 tokens or fewer.");
    return ids;
  }
  function mv(w, x, y) {
    const n = x.length;
    for (let r = 0, i = 0; r < y.length; r++) {
      let a = 0,
        b = 0,
        c = 0,
        d = 0;
      for (let j = 0; j < n; j += 4, i += 4) {
        a += w[i] * x[j];
        b += w[i + 1] * x[j + 1];
        c += w[i + 2] * x[j + 2];
        d += w[i + 3] * x[j + 3];
      }
      y[r] = a + b + c + d;
    }
  }
  function norm(x, w, y) {
    let a = 0;
    for (let j = 0; j < N; j++) a += x[j] * x[j];
    a = 1 / Math.sqrt(a / N + 1e-5);
    for (let j = 0; j < N; j++) y[j] = x[j] * a * w[j];
  }
  const blocks = Array.from({ length: 6 }, (_, l) =>
    Object.fromEntries(
      ["qkv", "out", "att", "ff", "up", "down"].map((k) => [
        k,
        net["blocks." + l + "." + k],
      ]),
    ),
  );
  function decoder() {
    const cache = blocks.map(() => [f(N * 256), f(N * 256)]),
      x = f(N),
      z = f(N),
      qkv = f(N * 3),
      a = f(N),
      s = f(256),
      up = f(1536),
      u = up.subarray(0, 768),
      logits = f(V);
    let t = 0;
    return function feed(id, last = true) {
      if (t >= 256) throw Error("Context is full.");
      x.set(net.emb.subarray(N * id, N * (id + 1)));
      for (let l = 0; l < 6; l++) {
        const w = blocks[l],
          [k, v] = cache[l];
        norm(x, w.att, z);
        mv(w.qkv, z, qkv);
        for (let j = 0; j < 2 * N; j += 2) {
          const r = t * Math.pow(1e4, -(j % 48) / 48),
            c = Math.cos(r),
            sn = Math.sin(r),
            h = qkv[j],
            b = qkv[j + 1];
          qkv[j] = h * c - b * sn;
          qkv[j + 1] = h * sn + b * c;
        }
        k.set(qkv.subarray(N, 2 * N), N * t);
        v.set(qkv.subarray(2 * N), N * t);
        a.fill(0);
        for (let off = 0; off < N; off += 48) {
          let mx = -Infinity,
            den = 0;
          for (let j = 0; j <= t; j++) {
            let dot = 0;
            for (let h = off; h < off + 48; h++) dot += qkv[h] * k[j * N + h];
            s[j] = dot / Math.sqrt(48);
            mx = Math.max(mx, s[j]);
          }
          for (let j = 0; j <= t; j++) {
            s[j] = Math.exp(s[j] - mx);
            den += s[j];
          }
          for (let j = 0; j <= t; j++) {
            let wt = s[j] / den;
            for (let h = off; h < off + 48; h++) a[h] += wt * v[j * N + h];
          }
        }
        mv(w.out, a, z);
        for (let j = 0; j < N; j++) x[j] += z[j];
        norm(x, w.ff, z);
        mv(w.up, z, up);
        for (let i = 0; i < 768; i++)
          u[i] = (u[i] * up[i + 768]) / (1 + Math.exp(-u[i]));
        mv(w.down, u, z);
        for (let j = 0; j < N; j++) x[j] += z[j];
      }
      t++;
      if (last) {
        norm(x, net.final, z);
        mv(net.emb, z, logits);
        return logits;
      }
    };
  }
  const name = (i) => parts[meta.words[i]].trim();
  function plan(ids, mix = 0.35) {
    const q = new Uint16Array(4);
    q.set(router.topics(ids, 0, ids.length, 4));
    const { best, feats, h } = router.route(q),
      hidden = f(32),
      mean = f(4),
      weights = f(8),
      topic = f(meta.words.length);
    const param = (i, j) => p.shared[j] + p["local.weight"][best[i] * 24 + j];
    for (let i = 0; i < 8; i++)
      for (let j = 0; j < 4; j++) {
        let v = param(i, 16 + j);
        for (let k = 0; k < 4; k++) v += feats[i * 4 + k] * param(i, 4 * j + k);
        hidden[i * 4 + j] = Math.tanh(v);
        mean[j] += hidden[i * 4 + j] / 8;
      }
    mv(p["semantic.weight"], h, topic);
    for (let w of q) if (w) topic[w] += p.copy[0];
    for (let i = 0; i < 8; i++) {
      let a = p.bias[0];
      for (let j = 0; j < 4; j++)
        a += param(i, 20 + j) * ((1 - mix) * hidden[i * 4 + j] + mix * mean[j]);
      weights[i] = Math.log1p(Math.exp(a));
      for (let j = 0; j < 6; j++) topic[futures[best[i] * 6 + j]] += weights[i];
    }
    topic[0] = 0;
    const shift = f(V),
      scored = [];
    for (let w = 1; w < topic.length; w++) {
      const id = meta.words[w];
      if (!q[0]) topic[w] = 0;
      shift[id] = Math.max(-2, Math.min(4, topic[w]));
      scored.push(w);
    }
    scored.sort((i, j) => topic[j] + p.prior[j] - topic[i] - p.prior[i]);
    const predicted = scored.slice(0, 6);
    return {
      q: [...q].filter(Boolean),
      shift,
      topic,
      predicted,
      words: q[0] ? predicted.map(name) : [],
      peers: Array.from(best, (row, i) => ({
        row,
        weight: weights[i],
        terms: [...futures.slice(6 * row, 6 * row + 6)]
          .filter(Boolean)
          .map(name),
      })),
    };
  }
  return { parts, encode, plan, decoder, meta, topics: router.topics, name };
}
if (typeof module !== "undefined") module.exports = storyModel;
