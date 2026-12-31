"use strict";
// Prompt features -> four coupled latent groups -> next lexical token.
// No lesson ID, retrieved body, function scaffold or decoding grammar.
function makeWriter({ words, params: w, tokens, span }) {
  const index = new Map(words.map((word, i) => [word, i + 1]));
  const dot = (a, b) => {
    let y = 0;
    for (let j = 0; j < a.length; j++) y += a[j] * b[j];
    return y;
  };
  function linear(x, key) {
    return w[key + ".weight"].map(
      (row, i) => dot(row, x) + (w[key + ".bias"]?.[i] || 0),
    );
  }
  function encode(text) {
    const terms =
      text
        .toLowerCase()
        .replace(/\b([123])\s*-?\s*d\b/g, "$1d")
        .match(/[a-z]+|[0-9]+d?/g) || [];
    const feats = [
      ...terms,
      ...terms.slice(1).map((t, i) => terms[i] + " " + t),
    ];
    const v = new Float64Array(96);
    for (const f of feats) {
      const row = w["word.weight"][index.get(f)];
      if (row) for (let i = 0; i < 96; i++) v[i] += row[i];
    }
    const peers = w.gate.map((_, i) =>
      linear(v.slice(24 * i, 24 * i + 24), "peer").map(Math.tanh),
    );
    const z = v.map((x, i) =>
      Math.tanh(
        x +
          w.gate[Math.floor(i / 24)].reduce(
            (y, g, j) => y + peers[j][i % 24] / (1 + Math.exp(-g)),
            0,
          ),
      ),
    );
    return { terms, z };
  }
  function generate(text) {
    const { z, terms } = encode(text);
    const history = Array(span).fill(0),
      trace = [];
    let source = "";
    for (let step = 0; step < 130; step++) {
      const input = Array.from(z).concat(
        ...history.map((t) => w["tok.weight"][t]),
      );
      const scores = linear(
        linear(input, "a").map((x) => Math.max(0, x)),
        "b",
      );
      const best = scores.indexOf(Math.max(...scores));
      const p = 1 / scores.reduce((s, x) => s + Math.exp(x - scores[best]), 0);
      trace.push({ token: tokens[best], p });
      if (!best) return { source, trace, terms };
      source += tokens[best];
      history.shift();
      history.push(best);
    }
    throw Error("The model did not finish the function.");
  }
  return { generate };
}
if (typeof module !== "undefined") module.exports = makeWriter;
