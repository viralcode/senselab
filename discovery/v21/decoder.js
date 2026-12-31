"use strict";
function loadNetworks(bytes, parser) {
  const end =
    new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true) + 4;
  const nets = JSON.parse(new TextDecoder().decode(bytes.subarray(4, end)));
  const floats = new Float32Array(
    bytes.buffer,
    bytes.byteOffset + end,
    (bytes.byteLength - end) / 4,
  );
  for (const m of Object.values(nets)) {
    m.ids = new Map(m.words.map((s, i) => [s, i + 1]));
    m.p = {};
    for (const [key, [offset, n, d]] of Object.entries(m.ranges)) {
      m.p[key] = d
        ? Array.from({ length: n }, (_, j) =>
            floats.subarray(offset + j * d, offset + (j + 1) * d),
          )
        : floats.subarray(offset, offset + n);
    }
  }
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  function linear(v, w, b, act) {
    const out = new Float64Array(w.length);
    for (let i = 0; i < out.length; i++) {
      let s = b ? b[i] : 0;
      const row = w[i];
      for (let j = 0; j < row.length; j++) s += row[j] * v[j];
      out[i] = act ? act(s) : s;
    }
    return out;
  }
  function tokenize(q, legacy = false) {
    const numbers = [];
    let norm = q.toLowerCase().replace(/\b([123])\s*-?\s*d\b/g, "$1d");
    if (!legacy)
      norm = norm.replace(/\b[0-9]+\b/g, (m) => {
        numbers.push(m.replace(/^0+(?=\d)/, ""));
        return " num" + numbers.length + " ";
      });
    const words = norm.match(/num[0-9]+|[a-z]+|[0-9]+d?/g) || [];
    if (numbers.length >= 2)
      words.push(
        +numbers[0] > +numbers[1] ? "descendingbounds" : "ascendingbounds",
      );
    return {
      numbers,
      words,
      grams: words.concat(words.slice(1).map((w, i) => words[i] + " " + w)),
    };
  }
  function vector(model, grams, weights) {
    const v = new Float64Array(weights[0].length);
    for (let f of grams) {
      const row = weights[model.ids.get(f)];
      if (row) for (let i = 0; i < v.length; i++) v[i] += row[i];
    }
    return v;
  }
  function route(q) {
    const m = nets.gate,
      w = m.p,
      t = tokenize(q);
    const logits = linear(
      vector(m, t.grams, w.vectors).map(Math.tanh),
      w.w,
      w.b,
    );
    const best = Math.max(...logits);
    const sum = logits.reduce((n, x) => n + Math.exp(x - best), 0);
    return m.labels
      .map((name, i) => ({ name, p: Math.exp(logits[i] - best) / sum }))
      .sort((a, b) => b.p - a.p);
  }
  function decode(q, name) {
    const t = tokenize(q, name === "arrays"),
      m = nets[name],
      w = m.p;
    if (name === "chains")
      q.toLowerCase()
        .split(/\b(?:and then|then|and)\b/)
        .forEach((part, i) => {
          for (let word of part.match(/[a-z]+/g) || [])
            t.grams.push(i + ":" + word);
        });
    const v = vector(m, t.grams, w["word.weight"]);
    const d = v.length / 4;
    const peers = w.gate.map((_, i) =>
      linear(v.subarray(i * d, (i + 1) * d), w["peer.weight"], null, Math.tanh),
    );
    const state = v.map((x, i) =>
      Math.tanh(
        x +
          w.gate[Math.floor(i / d)].reduce(
            (s, g, j) => s + sigmoid(g) * peers[j][i % d],
            0,
          ),
      ),
    );
    const window = Array(m.span).fill(0),
      trace = [];
    let line = 0,
      source = "",
      ended = false,
      loss = 0,
      worst = 1,
      unbound = false;
    const a = w["a.weight"],
      b = w["b.weight"],
      input = new Float64Array(a[0].length);
    input.set(state);
    for (
      let step = 0;
      step < m.stats.max_len + (w["pos.weight"] ? 0 : 15);
      step++
    ) {
      let k = state.length;
      for (let previous of window) {
        const row = w["tok.weight"][previous];
        input.set(row, k);
        k += row.length;
      }
      if (w["pos.weight"])
        input.set(w["pos.weight"][name === "chains" ? line : step], k);
      const scores = linear(
        linear(input, a, w["a.bias"], (x) => Math.max(x, 0)),
        b,
        w["b.bias"],
      );
      let selected = 0;
      for (let i = 1; i < scores.length; i++)
        if (scores[i] > scores[selected]) selected = i;
      let p =
        1 / scores.reduce((s, x) => s + Math.exp(x - scores[selected]), 0);
      let tok = m.tokens[selected],
        copy = /^@N([123])@$/.exec(tok);
      if (copy) {
        const value = t.numbers[+copy[1] - 1];
        if (value === undefined) unbound = true;
        tok = value ?? tok;
      }
      trace.push({ tok, p, copy: !!copy });
      worst = Math.min(worst, p);
      loss -= Math.log(p);
      if (!selected) {
        ended = true;
        break;
      }
      if (tok.startsWith("\n")) line++;
      source += tok;
      window.shift();
      window.push(selected);
    }
    let syntax = ended && !!source.trim() && !unbound;
    if (syntax && parser)
      parser.parse(source).iterate({
        enter(n) {
          if (n.type.isError) syntax = false;
        },
      });
    const fit = loss / trace.length;
    return {
      name,
      source,
      trace,
      syntax,
      worst,
      fit,
      ended,
      unbound,
      quality: fit + 0.08 * (1 - worst) + (syntax ? 0 : 3),
    };
  }
  function generate(prompt, override = "auto") {
    const q = prompt
      .trim()
      .toLowerCase()
      .replace(/_/g, " ")
      .replace(/\bwhileloop\b/g, "while loop")
      .replace(/\bforloop\b/g, "for loop");
    const ranked = route(q);
    const name = override === "auto" ? ranked[0].name : override;
    const original = decode(q, name);
    let best = original;
    if (original.worst < 0.93 || !original.syntax) {
      const trimmed = q
        .replace(
          /^(?:(?:can|could|would) you |please |create |show me |give me |make |write |a |an |the |simple |basic |in python |python |code (?:for|to) |function (?:for|to|that) )+/,
          "",
        )
        .replace(/ in python[?!. ]*$/, "")
        .trim();
      if (trimmed && trimmed !== q) {
        const second = decode(trimmed, name);
        if (second.quality < best.quality) best = second;
      }
    }
    // If a read request produced a file writer, try just the read action and input.
    // Never substitute code. The same model must generate the new candidate.
    const read =
      /\b(read|load|parse|open)\b(?:\s+(?:a|the|an|my))?\s+(csv|text|json|file)\b/.exec(
        q,
      );
    const writes = (src) =>
      /\bopen\([^)\n]*,\s*(?:mode\s*=\s*)?["'][wax]|\.write(?:text|rows?|lines)?\(|\.to_(csv|json)\(/i.test(
        src,
      );
    let readRetry = false;
    if (read && writes(best.source)) {
      const candidate = decode(read[0], name);
      if (
        writes(candidate.source) ||
        !candidate.syntax ||
        !/(?:\bread\w*\(|\.load\(|\.DictReader\(|\.reader\(|\.read_\w+\()/.test(
          candidate.source,
        )
      ) {
        throw Error(
          "SenseLab generated file writes for a read request. Try a shorter description of the input file.",
        );
      }
      readRetry = true;
      best = candidate;
    }
    const terms = tokenize(q).words;
    const known = terms.filter((x) => nets[name].ids.has(x));
    return {
      ...best,
      ranked,
      known,
      terms,
      readRetry,
      changed: best !== original,
    };
  }
  return { generate, decode, route };
}
if (typeof module !== "undefined") module.exports = loadNetworks;
