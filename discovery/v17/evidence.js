"use strict";
// The corpus is punctuation-stripped. Keep offsets into the retrieved window
// so excerpts can always be checked against the original tokens.
const Evidence = (() => {
  const split = (text) => text.split(/\s+/);
  const key = (word) => word.toLowerCase().replace(/^[^a-z]+|[^a-z]+$/g, "");
  const has = (text, terms) => {
    const present = new Set(split(text).map(key));
    return terms.length > 0 && terms.every((t) => present.has(t));
  };
  const leading =
    /^(?:but|and|if|when|then|yet|for|or|so|that|than|as|because|though|since|until|therefore)$/i;
  const trailing =
    /^(?:a|an|of|and|as|for|to|so|or|but|the|in|on|by|with|who|which|that|without|from|thy|his|my|your|not|no|shall|will|at|when|if|then|their|our|its|this|into|are|is|be|may|have|would|could|should|can|was|than|unto|these|whom|where|whose|like|though|but|because|until|now|when)$/i;
  const actor =
    /^(?:He|She|They|We|You|It|The|There|I|This|Let|Give|Take|Do|Make|O|In|For|But|When|And|If|How|No|All|By|Now|Then|Be|Beware|That|Those|To|On|Only|With|Yet|As|Thus|Who|What|So|Of|Or|From|Him|My|Thou|Ye|His|Their|Others|Such|A|Where|While)$/;
  function role(text, terms) {
    // Only describe visible constructions. Never infer doctrine or intent.
    const part = text.toLowerCase();
    if (/\b(?:i|we) (?:will|shall)\b/.test(part))
      return "First-person statement";
    if (
      /^(?:let|do not|beware|give|take|make|seek|keep|avoid|leave|judge|follow|speak|hold|control|remember|pray|honou?r)\b/.test(
        part,
      ) &&
      (/^[A-Z]/.test(text) || terms.includes(part.split(" ")[1]))
    )
      return "Instruction";
    if (/\b(?:but|rather than|than)\b/.test(part)) return "Contrast";
    if (/\b(?:if|unless|whenever)\b/.test(part)) return "Condition";
    if (/\b(?:because|therefore)\b/.test(part)) return "Reason";
    if (terms.some((t) => part.includes(t + " be to "))) return "Blessing";
    return "Passage";
  }
  function spans(text, terms) {
    const w = split(text),
      v = w.map(key),
      n = w.length;
    const find = new Set(terms),
      hits = v.map((t, i) => (find.has(t) ? i : -1)).filter((i) => i >= 0);
    if (!hits.length || !has(text, terms)) return [];
    const starts = new Set([0]),
      ends = new Set([n]);
    for (let i = 1; i < n; i++) {
      if (
        (actor.test(w[i]) && !trailing.test(w[i - 1]) && w[i] !== "I") ||
        (w[i] === "I" &&
          ["will", "shall", "say"].includes(v[i + 1]) &&
          !leading.test(w[i - 1])) ||
        (w[i][0] !== w[i][0].toLowerCase() &&
          find.has(v[i]) &&
          !trailing.test(w[i - 1]))
      ) {
        starts.add(i);
        ends.add(i);
      }
      if (
        leading.test(w[i - 1]) &&
        /^(?:let|make|give|be|act|do|seek|beware|leave|follow|return)$/i.test(
          w[i],
        )
      )
        starts.add(i);
    }
    // Offer local windows too, in case no reliable boundaries survive normalization.
    for (let i of hits) {
      for (let k of [3, 6, 10]) starts.add(Math.max(0, i - k));
      for (let k of [5, 9, 13]) ends.add(Math.min(n, i + k));
    }
    for (const i of hits) if (i > 0) starts.add(i - 1);
    const candidates = [];
    for (let a of starts)
      for (let b of ends) {
        const m = b - a;
        if (m < 7 || m > 24 || trailing.test(w[b - 1])) continue;
        const local = hits.filter((i) => i >= a && i < b);
        if (!local.length || new Set(local.map((i) => v[i])).size !== find.size)
          continue;
        const quote = w.slice(a, b).join(" ");
        if (
          /\b(?:they|he|she) (?:say|says|said)\b/i.test(quote) &&
          b < n &&
          m < 13
        )
          continue;
        if (
          a > 0 &&
          find.has(v[a]) &&
          /^[A-Z]/.test(w[a + 1]) &&
          !find.has(v[a + 1])
        )
          continue;
        const label = role(quote, terms);
        let score = 0;
        if (actor.test(w[a]) || /^[A-Z]/.test(w[a])) score += 0.65;
        if (b < n && /^[A-Z]/.test(w[b]) && !trailing.test(w[b - 1]))
          score += 1.15;
        if (leading.test(w[a])) score -= 0.32;
        if (b === n) score -= 0.8;
        if (a === 0 && !/^[A-Z]/.test(w[0])) score -= 0.5;
        if (
          a > 0 &&
          /^(?:no|not|never|without|neither|nor|don't|don’t)$/i.test(w[a - 1])
        )
          continue;
        if (label === "Instruction") score += 1.8;
        if (label === "First-person statement" || label === "Blessing")
          score += 0.85;
        if (label === "Contrast" || label === "Condition") score += 0.28;
        if (/\b(?:chapter|endeth|footnote|section)\b/i.test(quote)) score -= 2;
        if (/\b(?:says|saith|said)\s*$/i.test(quote)) score -= 1;
        if (/\b(?:of|the) [A-Z][a-z]+$/.test(quote) && find.has(v[b - 1]))
          score -= 0.4;
        score += 0.39 * Math.min(2, local.length - 1) - 0.05 * Math.abs(m - 15);
        if (local.at(-1) === b - 1) score -= 0.65;
        if (local[0] === a && !/^[A-Z]/.test(w[a])) score -= 0.65;
        if (
          b < n &&
          (/^[A-Z]/.test(w[b]) || b === n - 1) &&
          !["I", "His", "My", "He"].includes(w[b])
        )
          score += 0.42;
        if (
          a > 0 &&
          /^(?:of|the|his|my|your|thy|their|without|not|and|shall|may)$/i.test(
            w[a - 1],
          )
        )
          score -= 0.95;
        if (a > 0 && v[a - 1] === "of" && find.has(v[a])) continue;

        if (
          a > 0 &&
          /^[A-Z]/.test(w[b - 1]) &&
          !find.has(v[b - 1]) &&
          b < n &&
          /^[A-Z]/.test(w[b])
        )
          score -= 0.92;
        if (b === n && /^[A-Z]/.test(w[b - 1]) && !find.has(v[b - 1]))
          score -= 1.0;
        if (b < n && w[b] === "I" && !["will", "shall"].includes(v[b + 1]))
          score -= 1;
        if (
          b < n &&
          /^(?:now|but|then|so|when|for|yet|if|and|only|god|he|the|they|how|these|all|who|no|where|you|such|others|let|as|to|there|of)$/i.test(
            w[b],
          ) &&
          /^[A-Z]/.test(w[b])
        )
          score += 0.65;
        if (
          /^let\b/i.test(quote) &&
          b < n &&
          n - b <= 2 &&
          !trailing.test(w[n - 1])
        )
          score -= 2;
        if (
          a > 0 &&
          /^let\b/i.test(quote) &&
          b === n &&
          m >= 8 &&
          !find.has(v[b - 1])
        )
          score += 1.1;
        if (
          label === "Instruction" &&
          m <= 12 &&
          b < n &&
          /^[A-Z]/.test(w[b]) &&
          find.has(v[a + 1])
        )
          score += 0.8;
        if (
          m >= 16 &&
          local.length > 1 &&
          (label === "First-person statement" || label === "Blessing")
        )
          score += 0.4;
        if (
          /\b(?:when|if|but|and|as|of|by|for|until) (?:the|a|an|thy|his|her|my|our|your) [a-z]+$/i.test(
            quote,
          ) &&
          !find.has(v[b - 1])
        )
          score -= 0.85;
        if (
          v
            .slice(a, b)
            .some(
              (v0, i) =>
                find.has(v0) &&
                v[a + i - 1] === "of" &&
                /^[A-Z]/.test(w[a + i]) &&
                /^[A-Z]/.test(w[a + i - 2] || ""),
            )
        )
          score -= 1.9;
        if (
          /^(?:to|we|i|he|they|she|thou|you|it) \w+/.test(
            quote.toLowerCase(),
          ) &&
          m >= 7 &&
          b < n &&
          w[b] === "But"
        )
          score += 0.8;
        if (local[0] - a > 11 || b - 1 - local.at(-1) > 14) score -= 1;
        const breaks = rangeCount(w.slice(a + 1, b), actor);
        score -= 0.35 * Math.max(0, breaks - 1);
        candidates.push({ a, b, score, quote, label });
      }
    // A semantic match cannot recover a broken boundary. Rerank only
    // near-ties, discarding fragments of substantially lower quality.
    candidates.sort((x, y) => y.score - x.score);
    return candidates
      .filter((x) => x.score >= candidates[0].score - 0.45)
      .slice(0, 6);
  }
  function describe(e) {
    const phrase = e.quote;
    if (e.label === "First-person statement") {
      const m = phrase.match(/\b(?:I|We) (?:will|shall) .+?$/i);
      if (m && m[0].split(" ").length <= 8)
        return "includes the words “" + m[0] + "”";
      return "uses a first-person statement";
    }
    if (e.label === "Instruction") {
      // A capital after a preposition can be a place or person, not a sentence break.
      const chunks = split(phrase);
      const boundary = chunks.findIndex(
        (v, i) =>
          i > 0 && /^[A-Z][a-z]+/.test(v) && !trailing.test(chunks[i - 1]),
      );
      const action = chunks
        .slice(0, boundary < 0 ? chunks.length : boundary)
        .join(" ");
      if (
        !trailing.test(split(action).at(-1)) &&
        action.split(" ").length >= 4 &&
        action.split(" ").length <= 12
      )
        return "gives the instruction “" + action + "”";
      return "gives an instruction";
    }
    if (e.label === "Blessing") return "offers a blessing";
    if (e.label === "Condition") return "describes a condition";
    if (e.label === "Contrast") return "draws a contrast";
    if (e.label === "Reason") return "gives a reason";
    return "";
  }
  function summary(items, terms, names) {
    if (items.length < 2) return "";
    const theme = terms.map((t) => "“" + t + "”").join(" and ");
    if (items.length === 2) {
      const [a, b] = items;
      const x = describe(a),
        y = describe(b);
      if (
        a.label === "Instruction" &&
        b.label === "Instruction" &&
        x.includes("“") &&
        y.includes("“") &&
        x !== y
      ) {
        return (
          "Both passages call for action. The " +
          names[a.work] +
          " says " +
          x.slice(x.indexOf("“")) +
          ". The " +
          names[b.work] +
          " says " +
          y.slice(y.indexOf("“")) +
          "."
        );
      }
      if (x && y && x !== y)
        return (
          "Both passages mention " +
          theme +
          ". The " +
          names[a.work] +
          " excerpt " +
          x +
          ", while the " +
          names[b.work] +
          " excerpt " +
          y +
          "."
        );
      if (x && x === y)
        return "Both passages mention " + theme + ". Each " + x + ".";
    }
    return (
      "Each selected passage mentions " +
      theme +
      ". The surrounding wording is shown for each source."
    );
  }
  function rangeCount(words, re) {
    return words.filter((w) => re.test(w)).length;
  }
  function plan(items, terms, keys, comparison) {
    // Never use one work as a proxy for both sides. A missing side is a result.
    let selected = [];
    const goal = keys.length ? keys : [...new Set(items.map((v) => v.row[0]))];
    for (const k of comparison ? goal : [null]) {
      const pool = [];
      items.forEach((item, position) => {
        if (k !== null && item.row[0] !== k) return;
        const best = item.focus ?? spans(item.s, terms)[0];
        if (best)
          pool.push({
            ...best,
            position,
            work: item.row[0],
            quality: best.score + 0.65 * item.score,
          });
      });
      if (pool.length)
        selected.push(pool.sort((a, b) => b.quality - a.quality)[0]);
    }
    const missing = comparison
      ? goal.filter((k) => !selected.some((e) => e.work === k))
      : [];
    const complete = comparison
      ? missing.length === 0 && selected.length >= 2
      : selected.length === 1;
    return { selected, missing, complete };
  }
  return { plan, spans, has, role, summary };
})();
if (typeof module !== "undefined") module.exports = Evidence;
