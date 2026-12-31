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
  function route(q, model = "selector") {
    const m = nets[model],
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
    if (syntax && parser && name !== "steps")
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

  function compose(parts) {
    // The model writes the def, indentation, statements and return. Only
    // boundaries and the position of the clause are supplied by this loop.
    const fragments = parts.map((q, i) =>
      decode(
        (i === 0 ? "beginstep " : "morestep ") +
          (i === parts.length - 1 ? "endstep " : "nextstep ") +
          q,
        "steps",
      ),
    );
    const trace = fragments.flatMap((r) => r.trace),
      source = fragments.map((r) => r.source).join("");
    let syntax = fragments.every((r) => r.syntax);
    if (syntax && parser)
      parser.parse(source).iterate({
        enter(n) {
          if (n.type.isError) syntax = false;
        },
      });
    const worst = Math.min(...fragments.map((r) => r.worst));
    const fit = fragments.reduce((s, r) => s + r.fit, 0) / parts.length;
    return {
      name: "steps",
      syntax,
      trace,
      source,
      worst,
      fit,
      quality: fit + 0.08 * (1 - worst) + (syntax ? 0 : 3),
      unbound: fragments.some((f) => f.unbound),
      clauses: parts.length,
    };
  }
  function generate(prompt, override = "auto") {
    const q = prompt
      .trim()
      .toLowerCase()
      .replace(/_/g, " ")
      .replace(/\bwhileloop\b/g, "while loop")
      .replace(/\bforloop\b/g, "for loop");
    const ranked = route(q),
      old = route(q, "gate"),
      terms = tokenize(q).words;
    const parts = q
      .split(
        /\s*(?:\b(?:and\s+then|then|followed by|after that|next up)\b|;|->|→|\n)\s*/,
      )
      .map((x) => x.replace(/^[,.\s]+|[,.\s]+$/g, ""))
      .filter(Boolean);
    if (parts.length > 14) throw Error("Try a shorter sequence of steps.");
    const chain = parts.length > 1;
    const unique = Array.from(new Set(terms));
    const specific = unique.filter(
      (k) =>
        nets.selector.counts[k] &&
        nets.selector.counts[k] <= 3 &&
        k.length >= 3,
    );
    let preferred = ranked[0].name;
    if (!["steps", "tasks"].includes(preferred) && old[0].p > 0.9)
      preferred = old[0].name;
    const experts = nets.selector.labels.filter((k) => k !== "chains");
    if (specific.length) {
      const matches = experts.filter((n) =>
        specific.every((w) => nets[n].ids.has(w)),
      );
      if (matches.length === 1) preferred = matches[0];
    }
    if (chain) preferred = "steps";
    const name = override === "auto" ? preferred : override;
    const original =
      name === "steps" ? compose(parts.length ? parts : [q]) : decode(q, name);
    let best = original;
    if (
      name !== "steps" &&
      (original.worst < 0.93 || !original.syntax || specific.length)
    ) {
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
    if (
      specific.length &&
      name !== "practical" &&
      name !== "steps" &&
      name !== "loops" &&
      name !== "arrays"
    ) {
      const focused = terms
        .filter((w) => nets.selector.counts[w] <= 12 && nets[name].ids.has(w))
        .join(" ");
      if (focused && focused !== q && best.worst < 0.94) {
        const r = decode(focused, name);
        if (r.quality < best.quality) best = r;
      }
    }
    // A confident short paraphrase or runner-up can recover a routing mistake.
    if (
      override === "auto" &&
      !chain &&
      (!best.syntax || best.worst < 0.64 || ranked[0].p < 0.6)
    ) {
      const brief = q
        .replace(
          /\b(a|the|please|me|to|how|you|could|can|write|function|for|that|given|python|of|code|create|in|using|implement|return|check|whether|find|is|from|program|show|compute|calculate)\b/g,
          " ",
        )
        .replace(/\s+/g, " ")
        .trim();
      const trials = [];
      if (brief && brief !== q) trials.push([brief, route(brief)[0].name]);
      if (!best.syntax || best.worst < 0.55)
        trials.push([q, ranked[1].name], [q, old[0].name]);
      for (const [text, n] of trials) {
        if (n === name && text === q) continue;
        const other = n === "steps" ? compose([text]) : decode(text, n);
        if (
          other.syntax &&
          other.worst > 0.8 &&
          other.quality < best.quality * 0.65
        )
          best = other;
      }
    }
    // Preserve explicit list-output requirements across conflicting routes.
    if (
      override === "auto" &&
      !chain &&
      /\b(?:as|return|produce|output) (?:a )?list\b/.test(q)
    ) {
      const buildsList = (r) =>
        /\b(?:list\(|\.append\()|=\s*\[|return\s*\[/.test(r.source);
      if (!buildsList(best)) {
        for (const n of new Set([old[0].name, ranked[1].name])) {
          const trial = decode(q, n);
          if (trial.syntax && trial.worst > 0.75 && buildsList(trial)) {
            best = trial;
            break;
          }
        }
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

    const known = terms.filter((x) => nets[best.name].ids.has(x));
    return {
      ...best,
      ranked,
      known,
      terms,
      readRetry,
      changed: best !== original,
    };
  }
  function candidates(prompt) {
    const base = generate(prompt),
      out = [base],
      seen = new Set([base.source]);
    const add = (r) => {
      if (r.syntax && !seen.has(r.source)) {
        out.push(r);
        seen.add(r.source);
      }
    };
    const trimmed = prompt
      .toLowerCase()
      .replace(
        /\b(a|the|please|me|to|how|you|could|can|write|function|for|that|given|python|of|code|create|in|using|implement|return|check|whether|find|is|from|program|show|calculate)\b/g,
        " ",
      )
      .replace(/\s+/g, " ")
      .trim();
    const names = [
      ...new Set([
        base.name,
        ...base.ranked.map((x) => x.name),
        "general",
        "algos",
      ]),
    ];
    for (const n of names) {
      try {
        add(generate(prompt, n));
      } catch {}
      if (trimmed && trimmed !== prompt)
        try {
          add(generate(trimmed, n));
        } catch {}
    }
    return out;
  }
  function guide(rows) {
    const m = nets.guide,
      w = m.p,
      mean = new Float64Array(80);
    for (const [xs, y] of rows) {
      const arr = xs.concat([0, 0, 0]).slice(0, 3);
      const f = [xs.length / 3];
      for (const x of [y, ...arr])
        f.push(
          (Math.sign(x) * Math.log1p(Math.abs(x))) / 6,
          +(x < 0),
          +(x === 0),
          +(x === 1),
          ((x % 2) + 2) % 2,
        );
      for (const x of arr)
        f.push(
          +(x === y),
          +(x < y),
          +(Math.abs(x) < Math.abs(y)),
          +(x !== 0 && y % x === 0),
          +(y !== 0 && x % y === 0),
          +(x * x === y),
          +(Math.abs(x) === y),
        );
      const h = linear(f, w["encode.weight"], w["encode.bias"]);
      const peers = w.links.map((_, i) =>
        linear(
          h.subarray(i * 20, i * 20 + 20),
          w["peer.weight"],
          null,
          Math.tanh,
        ),
      );
      h.forEach((x, i) => {
        mean[i] +=
          Math.tanh(
            x +
              w.links[Math.floor(i / 20)].reduce(
                (a, v, j) => a + sigmoid(v) * peers[j][i % 20],
                0,
              ),
          ) / rows.length;
      });
    }
    const h = linear(mean, w["hidden.weight"], w["hidden.bias"], (x) =>
      Math.max(x, 0),
    );
    return linear(h, w["out.weight"], w["out.bias"], sigmoid);
  }
  return { generate, decode, route, candidates, guide };
}
if (typeof module !== "undefined") module.exports = loadNetworks;
