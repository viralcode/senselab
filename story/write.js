"use strict";
function storyWriter(m, alpha) {
  const lexicon = new Set(globalThis.storyWords),
    prefixes = new Set();
  for (const word of lexicon)
    for (let j = 1; j <= word.length; j++) prefixes.add(word.slice(0, j));
  const forms = m.parts.map((s) => s.toLowerCase());
  function constrain(x, raw, promptTerms) {
    const stem = (raw.match(/[a-z]+$/i)?.[0] || "").toLowerCase();
    const close = !stem || lexicon.has(stem) || promptTerms.has(stem);
    for (let k = 2; k < x.length; k++) {
      const s = forms[k],
        continuation = /^[a-z]/.test(s),
        term = s.trim();
      if (continuation && !raw) {
        x[k] = -Infinity;
        continue;
      }
      if (!continuation && !close) {
        x[k] = -Infinity;
        continue;
      }
      if (/^[a-z]+$/.test(term)) {
        const candidate = continuation ? stem + term : term;
        if (!prefixes.has(candidate) && !promptTerms.has(candidate))
          x[k] = -Infinity;
      }
    }
  }
  function rng(seed) {
    let x = seed | 0;
    return () => {
      x = (x + 0x6d2b79f5) | 0;
      let t = Math.imul(x ^ (x >>> 15), 1 | x);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function sample(scores, ids, rand, temp) {
    const length = ids.length;
    // Reduce repeated clauses without forcing novel words or a predetermined ending.
    for (let j = 0; j < length - 3; j++)
      if (
        ids[j] === ids[length - 3] &&
        ids[j + 1] === ids[length - 2] &&
        ids[j + 2] === ids[length - 1]
      )
        scores[ids[j + 3]] -= 2.8;
    if (ids[length - 1] > 2) scores[ids[length - 1]] -= 2;
    const best = [];
    for (let id = 2; id < scores.length; id++) {
      if (best.length === 40 && scores[id] <= scores[best[39]]) continue;
      let i = best.length;
      while (i && scores[best[i - 1]] < scores[id]) i--;
      best.splice(i, 0, id);
      if (best.length > 40) best.pop();
    }
    if (temp === 0) return best[0];
    const ps = best.map((i) => Math.exp((scores[i] - scores[best[0]]) / temp));
    const sum = ps.reduce((a, b) => a + b, 0);
    let z = 0;
    for (let p of ps) {
      z += p;
      if (z >= 0.94 * sum) break;
    }
    let u = rand() * z;
    for (let j = 0; j < ps.length; j++) {
      u -= ps[j];
      if (u <= 0) return best[j];
    }
    return best[0];
  }
  function review(text, ids, pl, linked) {
    const words = text.toLowerCase().match(/[a-z]+/g) || [],
      seen = new Set();
    let repeats = 0;
    for (let i = 3; i < words.length; i++) {
      const chunk = words.slice(i - 3, i + 1).join(" ");
      if (seen.has(chunk)) repeats++;
      seen.add(chunk);
    }
    const tokens = new Set(ids.map((id) => m.meta.lut[id]));
    const anchors = pl.q.filter((x) => tokens.has(x)).length;
    const forecast = linked
      ? pl.predicted.filter((x) => tokens.has(x)).length
      : 0;
    const closed = /[.!?]"?$/.test(text);
    const score =
      anchors +
      0.3 * forecast +
      Number(closed) -
      1.2 * repeats -
      0.7 * ((text.match(/"/g) || []).length % 2) -
      Number(words.length < 18);
    return { score: +score.toFixed(2), anchors, forecast, repeats, closed };
  }
  // Each yield is one model step, so the UI can pause or cancel between tokens.
  function* draft(
    prompt,
    {
      seed = 17,
      limit = 112,
      temperature = 0.76,
      linked = true,
      note = "",
      guard = true,
      facts = true,
    } = {},
  ) {
    const opening = prompt.trim(),
      context = (note.trim() ? note.trim() + " " : "") + opening;
    const ids = m.encode(context),
      n = ids.length;
    const feed = m.decoder(),
      random = rng(seed),
      pl = m.plan(ids);
    const intervention =
      facts && m.intervention ? m.intervention(context) : null;
    let x,
      raw = "",
      end = false,
      changes = 0;
    yield { phase: "plan", pl, n };
    for (let j = 0; j < n; j++) {
      x = feed(ids[j], j === n - 1);
      if (j % 8 === 7) yield { phase: "prompt", count: j + 1 };
    }
    const promptTerms = new Set(context.toLowerCase().match(/[a-z]+/g) || []);
    const max = Math.min(limit, 256 - n);
    for (let i = 0; i < max; i++) {
      if (linked && pl.q.length) {
        let a = 2,
          b = 2;
        for (let k = 2; k < x.length; k++) if (x[k] > x[a]) a = k;
        for (let k = 2; k < x.length; k++) {
          x[k] += alpha * pl.shift[k];
          if (x[k] > x[b]) b = k;
        }
        changes += Number(a !== b);
      }
      const expected = intervention?.adjust(x, raw);
      if (guard) constrain(x, raw, promptTerms);
      const id = sample(x, ids, random, temperature);
      if (expected !== undefined && id !== expected) intervention.cancel();
      if (id === 2) {
        end = true;
        break;
      }
      ids.push(id);
      raw += m.parts[id];
      yield { phase: "text", raw, count: i + 1 };
      if (i >= max - 18 && /[.!?]"?$/.test(raw)) break;
      if (i < max - 1) x = feed(id);
    }
    // Omit an unfinished tail only when at least one complete sentence remains.
    let text = raw;
    if (!end && !/[.!?]"?$/.test(text)) {
      const match = [...text.matchAll(/[.!?]"?(?=\s)/g)].pop();
      if (match && match.index > 10)
        text = text.slice(0, match.index + match[0].length);
    }
    const used = ids.slice(n);
    let chars = 0;
    const visible = used.filter((id) => {
      chars += m.parts[id].length;
      return chars <= text.length;
    });
    return {
      ...(intervention ? { reads: intervention.events } : {}),
      opening,
      text,
      changes,
      generated: used.length,
      trimmed: raw.length - text.length,
      seed,
      review: review(text, visible, pl, linked),
      topics: linked ? pl.words : [],
    };
  }
  function run(prompt, opts) {
    const it = draft(prompt, opts);
    let r;
    do {
      r = it.next();
    } while (!r.done);
    return r.value;
  }
  return { draft, run };
}
if (typeof module !== "undefined") module.exports = storyWriter;
