"use strict";
function improvedModel(
  factory,
  cx,
  group,
  pointers,
  encoder,
  trust,
  refined,
  { useRefiner = false, blocked = new Set() } = {},
) {
  const unpack = (obj) =>
    Object.fromEntries(
      Object.entries(obj).map(([k, [_, s]]) => [
        k,
        new Float32Array(
          Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer,
        ),
      ]),
    );
  const net = unpack(trust),
    peer = unpack(refined);
  function layer(p, name, h) {
    const w = p[name + ".weight"];
    return p[name + ".bias"].map((v, i) => {
      for (let j = 0; j < h.length; j++) v += w[i * h.length + j] * h[j];
      return v;
    });
  }
  const sigmoid = (v) => 1 / (1 + Math.exp(-v));
  function transform(z, index, score) {
    return z.map((h, i) => {
      const msg = new Float32Array(h.length);
      let den = 0.08;
      for (let j = i * 5; j < i * 5 + 5; j++) {
        let a = score[j] ** 2;
        den += a;
        for (let k = 0; k < h.length; k++)
          msg[k] += a * (z[index[j]][k] - h[k]);
      }
      const delta = msg.map((v) => v / den);
      const gate = layer(peer, "mix", [...h, ...delta]).map(sigmoid);
      const local = h.map((v, k) => v + gate[k] * delta[k]);
      const y = layer(peer, "proj", [
        ...local,
        ...local.map((v) => 0.2 * Math.tanh(6 * v)),
      ]);
      const norm = Math.hypot(...y) || 1;
      return y.map((v) => v / norm);
    });
  }
  function policy(records, evidence) {
    const keys = [...evidence.keys()],
      decisions = [],
      allowed = new Set();
    // Only explicitly marked endpoints may support updating another network.
    const verified = new Map(keys.map((k) => [k, new Set()]));
    for (let r of records)
      if (r.manual)
        verified
          .get(r.key)
          .add(JSON.stringify(r.names.map((s) => s.toLowerCase())));
    const overlap = (a, b) => {
      let n = 0;
      for (let pair of a) if (b.has(pair)) n++;
      return n;
    };
    const counts = keys.map((a) =>
      keys.map((b) =>
        a === b ? 0 : overlap(verified.get(a), verified.get(b)),
      ),
    );
    const reversed = keys.map(
      (a) =>
        new Set(
          [...verified.get(a)].map((p) =>
            JSON.stringify(JSON.parse(p).reverse()),
          ),
        ),
    );
    for (let i = 0; i < keys.length; i++)
      for (let j = 0; j < i; j++) {
        const a = keys[i],
          b = keys[j],
          x = verified.get(a),
          y = verified.get(b),
          n = counts[i][j];
        const reverse = overlap(reversed[i], y);
        if (!n && !reverse && !overlap(evidence.get(a), evidence.get(b)))
          continue;
        let rival = 0;
        for (let k = 0; k < keys.length; k++)
          if (k !== i && k !== j)
            rival = Math.max(rival, counts[i][k], counts[j][k]);
        const lo = Math.min(x.size, y.size) || 1,
          hi = Math.max(x.size, y.size) || 1;
        const features = [
          Math.min(n, 10) / 10,
          n / lo,
          n / hi,
          Math.min(rival, 10) / 10,
          (n - rival) / Math.max(hi, rival),
        ];
        const score = sigmoid(
          layer(net, "2", layer(net, "0", features).map(Math.tanh))[0],
        );
        const veto = JSON.stringify([a, b].sort());
        const reason = blocked.has(veto)
          ? "Blocked by you"
          : reverse
            ? "Reversed evidence"
            : n < 3
              ? "Need three distinct marked pairs"
              : rival >= n
                ? "Competing link"
                : score < 0.9
                  ? "Weak support"
                  : null;
        if (!reason) {
          allowed.add(JSON.stringify([a, b]));
          allowed.add(JSON.stringify([b, a]));
        }
        decisions.push({ a, b, n, rival, reverse, score, reason, veto });
      }
    return { allow: (a, b) => allowed.has(JSON.stringify([a, b])), decisions };
  }
  const find = (words) => {
    const choices = pointers.rank(words);
    return {
      ...choices[0],
      alternatives: choices.slice(1),
      margin: choices[0].score - choices[1].score,
    };
  };
  return factory(
    cx,
    null,
    null,
    group,
    encoder,
    {},
    { find, policy, transform: useRefiner ? transform : null },
  );
}
if (typeof module !== "undefined") module.exports = improvedModel;
