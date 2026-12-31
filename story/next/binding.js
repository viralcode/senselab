"use strict";
function eventMemory(e, models) {
  const empty = () => [1, ...e.colors.map(() => 0)];
  const linear = (x, w, b) =>
    w.map((row, i) => row.reduce((s, k, j) => s + k * x[j], b[i]));
  function step(state, frame, mode = "linked") {
    const p = models[mode === "isolated" ? "isolated" : "linked"],
      nil = empty(),
      gates = [];
    const next = frame.features.map((x, i) => {
      const h = linear(x, p["0.weight"], p["0.bias"]).map(Math.tanh);
      const z = linear(h, p["2.weight"], p["2.bias"]);
      const mx = Math.max(...z),
        exp = z.map((t) => Math.exp(t - mx)),
        sum = exp.reduce((a, b) => a + b, 0);
      const g = exp.map((a) => a / sum);
      gates.push(g);
      const other =
        mode === "linked" && frame.edges[i] >= 0 ? state[frame.edges[i]] : nil;
      return state[i].map(
        (a, c) =>
          a * g[0] +
          nil[c] * g[1] +
          Number(frame.color === c) * g[2] +
          other[c] * g[3],
      );
    });
    return { next, gates };
  }
  function decode(row) {
    const value = Math.max(...row),
      index = row.indexOf(value);
    return {
      answer: value >= 0.85 && index ? e.colors[index - 1] : null,
      value,
      distribution: row,
    };
  }
  function query(text) {
    const s = text.replace(/[’‘]/g, "'").trim();
    const a = /\bwhat colou?r (?:was|is) ([a-z]+)'s ([a-z]+)\s*\??$/i.exec(s);
    const b = /\b([a-z]+)'s ([a-z]+) (?:was|is)(?: now)?$/i.exec(s);
    const match = a || b;
    if (!match) return null;
    return {
      name: match[1],
      object: match[2].toLowerCase(),
      facts: s.slice(0, match.index).trim(),
      question: !!a,
    };
  }
  // The parser proposes possible keys from capitalized words. No owner/color assignment happens here.
  function read(facts, who, object, mode = "linked") {
    const groups = facts
      .replace(/[’‘]/g, "'")
      .replace(/[^.!?;\n]+\?/g, " ")
      .split(/[.!?;\n]+|,?\s+(?:and|but|then)\s+(?=[A-Z][a-z]+\b)/)
      .map((x) => x.trim())
      .filter(Boolean);
    const proper = groups
      .flatMap(e.tokenize)
      .filter(
        (w) =>
          /^[A-Z]/.test(w) &&
          !/^(A|An|The|Later|Now|After|Actually|Then|One|Next|First|Finally|When|Yesterday|Today|They|He|She|It|We|I|What|But|On|In|At|Meanwhile|Afterwards|Before)$/.test(
            w,
          ),
      );
    const names = Array.from(
      new Set([who.toLowerCase(), ...proper.map(e.clean)]),
    ).slice(0, 64);
    let state = names.map(empty);
    const history = [];
    for (let line of groups) {
      const f = e.describe(line, names, [object]);
      const { next, gates } = step(state, f, mode);
      const changes = [];
      for (let i = 0; i < names.length; i++) {
        const g = gates[i],
          a = g.indexOf(Math.max(...g));
        if (!a) continue;
        changes.push({
          name: names[i],
          from: a === 3 ? names[f.edges[i]] : null,
          action:
            a === 2 && !f.color
              ? "clear"
              : ["keep", "clear", "write", "receive"][a],
          answer: decode(next[i]).answer,
        });
      }
      if (changes.length) history.push({ line, changes });
      state = next;
    }
    return { who, object, history, ...decode(state[0]) };
  }
  function ask(text, mode = "linked") {
    const q = query(text);
    return q ? { ...q, ...read(q.facts, q.name, q.object, mode) } : null;
  }
  return { ask, read, step, empty, query };
}
if (typeof module !== "undefined") module.exports = eventMemory;
