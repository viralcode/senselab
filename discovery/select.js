"use strict";
// Choose one contiguous span for each of two endpoints. The tokens may occur in either order.
function selectMentions(words, logits) {
  function candidates(kind) {
    const out = [];
    for (let a = 0; a < words.length; a++) {
      let sum = 0;
      for (let b = a; b < Math.min(words.length, a + 10); b++) {
        let i = 5 * b;
        sum +=
          logits[i + kind + Number(b > a)] - logits[i] - (b > a ? 0.82 : 1.1);
        out.push({ a, b, score: sum / Math.sqrt(b + 1 - a) });
      }
    }
    return out.sort((a, b) => b.score - a.score);
  }
  const heads = candidates(1),
    tails = candidates(3);
  let score = -Infinity,
    pair;
  for (let h of heads) {
    if (h.score + tails[0].score <= score) break;
    for (let t of tails) {
      if (t.score + h.score <= score) break;
      if (t.a > h.b || h.a > t.b) {
        score = h.score + t.score;
        pair = [h, t];
        break;
      }
    }
  }
  if (!pair) throw Error("The sentence needs at least two words.");
  const names = pair.map((r) => words.slice(r.a, r.b + 1).join(" "));
  const masked = words.slice();
  pair.forEach(({ a, b }, i) => {
    masked.fill("", a, b + 1);
    masked[a] = i ? "@second@" : "@first@";
  });
  return {
    text: masked.join(" "),
    names,
    spans: pair.map(({ a, b }) => [a, b]),
    weak: pair.some((x) => x.score < 0),
  };
}
if (typeof module !== "undefined") module.exports = selectMentions;
