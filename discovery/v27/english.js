// Equivalent to language.py. The encoder predicts one English word per position.
// No Python source or function library is present in this layer.
function createTranslator(meta) {
  const index = new Map(meta.features.map((s, i) => [s, i]));
  const valid = new Set(meta.valid);
  const { encode, decode } = meta.weights;
  function checkInput(text, words) {
    const unknown = words.filter((w) => !index.has("w:" + w));
    if (words.length > 24 || unknown.length * 2 >= words.length)
      throw Error("Too many unfamiliar words.");
    if (
      /\b(not|never|except|unless|without|don't|dont|isn't|isnt|avoid|neither|instead|excluding|rather)\b/.test(
        text,
      ) &&
      text !== "measure lines without surrounding spaces" &&
      !(
        text.includes("not equal to") &&
        !/\b(not|never|except|unless|without|avoid)\b/.test(
          text.replace("not equal to", ""),
        )
      )
    )
      throw Error("Unsupported negative or conditional wording.");
    for (const [a, b] of [
      ["above", "below"],
      ["ascending", "descending"],
      ["smallest", "largest"],
      ["first", "last"],
      ["upper", "lower"],
      ["left", "right"],
      ["add", "subtract"],
      ["least", "most"],
    ]) {
      if (words.includes(a) && words.includes(b) && !text.includes(" to "))
        throw Error("Conflicting directions in one step.");
    }
    if (
      /\b(randomly|random|shuffle|median|mode|product|encrypt|recursively|weighted|factorial|database|network|json|http|prime|evenly|every third)\b/.test(
        text,
      ) ||
      (/\b(odd|even)\b/.test(text) && !text.includes("indexed"))
    )
      throw Error("Operation outside the workflow language.");
  }
  return function translate(text, value) {
    const words = text.split(" ");
    checkInput(text, words);
    const counts = new Map();
    function add(key, weight) {
      const j = index.get(key);
      if (j !== undefined)
        counts.set(j, (counts.get(j) || 0) + weight * meta.scales[j]);
    }
    for (const [p, w] of words.entries()) {
      add("w:" + w, 1);
      const padded = "^" + w + "$";
      for (let i = 0; i < w.length; i++)
        add("c:" + padded.slice(i, i + 3), 0.52 / Math.sqrt(w.length));
      if (p) add("b:" + words[p - 1] + " " + w, 0.72);
    }
    const norm = Math.hypot(...counts.values());
    if (!norm) throw Error("Unknown instruction.");
    const h = new Float64Array(encode[0].length);
    for (const [i, v] of counts)
      for (let j = 0; j < h.length; j++) h[j] += (v * encode[i][j]) / norm;
    for (let j = 0; j < h.length; j++) h[j] = Math.tanh(h[j]);
    const magnitude = Math.max(1e-6, Math.hypot(...h));
    const scores = new Float64Array(decode[0].length);
    for (let i = 0; i < h.length; i++)
      for (let j = 0; j < scores.length; j++)
        scores[j] += (h[i] * decode[i][j]) / magnitude;
    const result = [];
    let offset = 0;
    for (const group of meta.groups) {
      const s = scores.subarray(offset, offset + group.length);
      const best = Math.max(...s);
      const prob = 1 / s.reduce((total, x) => total + Math.exp(x - best), 0);
      if (prob < meta.threshold) throw Error("Uncertain wording.");
      const token = group[s.indexOf(best)];
      if (!token) break;
      result.push(token);
      offset += group.length;
    }
    const q = result.join(" ");
    if (
      !valid.has(q) ||
      q.split("@1@").length - 1 !== Number(value !== null) ||
      (text.includes("not equal to") && q !== "keep numbers different from @1@")
    )
      throw Error("No supported interpretation.");
    return q;
  };
}
function instructions(prompt, translate) {
  let request = prompt
    .trim()
    .replace(/[?!]+$/, "")
    .trim();
  if (request.endsWith(".") && !request.endsWith(" ."))
    request = request.slice(0, -1);
  const parts = request.split(
    /\s*(?:\b(?:and\s+)?then\b|;|\n+|,\s*(?:next|finally)\b)\s*/i,
  );
  if (parts.length < 2 || parts.length > 16)
    throw Error("Use 2 to 16 steps linked with then.");
  return parts.map((part, i) => {
    try {
      const cleaned = part
        .replace(/^[ ,]+|[ ,]+$/g, "")
        .replace(/^(?:first|next|finally),\s*/i, "")
        .replace(/(>=|<=|!=|(?<![!<>])[<>])(?=-?\d)/g, "$1 ");
      const [text, value] = normalize(cleaned);
      return [translate(text, value), value];
    } catch (err) {
      throw Error("Step " + (i + 1) + ". " + err.message);
    }
  });
}
