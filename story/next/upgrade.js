"use strict";
function storyUpgrade(model, weights, rank, memory) {
  const dict = new Map(model.parts.map((s, i) => [s, i]));
  const table = new Map(model.parts.map((s, i) => [s, weights.ranks[i]]));
  for (let [k, v] of Object.entries(rank)) table.set(k, v);
  function encode(text) {
    const s = text
      .normalize("NFKD")
      .replace(/[“”]/g, '"')
      .replace(/[‘’]/g, "'")
      .replace(/[—–]/g, "-")
      .replace(/\s+/g, " ")
      .replace(/[^ -~]/g, "")
      .trim();
    if (!s) throw Error("Enter an English opening.");
    const out = [1];
    for (const w of (" " + s).match(/ ?[a-zA-Z]+| ?[0-9]| ?[^a-zA-Z0-9 ]| /g)) {
      const seq = [...w].map((x) => ({ x, ids: [dict.get(x)] }));
      while (seq.length > 1) {
        let best = -2e9,
          pos = -1;
        for (let j = 0; j < seq.length - 1; j++) {
          const score = table.get(seq[j].x + seq[j + 1].x);
          if (score > best) {
            best = score;
            pos = j;
          }
        }
        if (pos < 0) break;
        const a = seq[pos],
          b = seq[pos + 1],
          x = a.x + b.x;
        seq.splice(pos, 2, {
          x,
          ids: dict.has(x) ? [dict.get(x)] : a.ids.concat(b.ids),
        });
      }
      for (const p of seq) out.push(...p.ids);
    }
    if (out.length > 128)
      throw Error(
        "Keep the story opening and personal note within 127 tokens. The memory reader can check longer stories.",
      );
    return out;
  }
  // Combine a confident graph read with the decoder's actual distribution.
  function mix(scores, id, mass) {
    const mx = Math.max(...scores);
    let z = 0;
    for (let x of scores) z += Math.exp(x - mx);
    let logZ = mx + Math.log(z);
    const p = Math.exp(scores[id] - logZ);
    // Equivalent to (1-mass)*P + mass*one_hot(id), up to the common logit offset.
    scores[id] = logZ + Math.log(p + mass / (1 - mass));
    return { before: p, after: p * (1 - mass) + mass };
  }
  function intervention(context) {
    const events = [];
    let pending = [],
      strength = 0,
      last = null;
    function adjust(x, raw) {
      if (!pending.length) {
        const s = context + raw;
        if (!/(?:\b(?:is|was|now)|[?])\s*$/i.test(s)) return;
        const q = memory.ask(s);
        if (!q?.answer) return;
        pending = encode(q.answer).slice(1);
        strength = 0.985 * q.value;
        last = {
          name: q.name,
          object: q.object,
          answer: q.answer,
          step: raw.length,
          weight: strength,
        };
        events.push(last);
      }
      const target = pending.shift(),
        stats = mix(x, target, strength);
      if (last.before === undefined) Object.assign(last, stats);
      return target;
    }
    return {
      adjust,
      events,
      cancel: () => {
        pending = [];
      },
    };
  }
  return { ...model, encode, intervention, memory, mix };
}
if (typeof module !== "undefined") module.exports = storyUpgrade;
