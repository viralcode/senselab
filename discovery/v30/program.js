// Raw prompt → Python translation. No task labels, prototypes, grammar,
// rank parser, code strings, example-based search or execution at inference.
function programWriter(spec, weights, gru, linear, softmax, top, dot) {
  const ids = new Map(spec.words.map((word, i) => [word, i]));
  const d = spec.width;
  for (const [name, [scale, raw]] of Object.entries(spec.weights)) {
    const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
    weights["program." + name] = Float32Array.from(
      new Int8Array(bytes.buffer),
      (x) => x * scale,
    );
  }
  function row(name, i) {
    return weights["program." + name + ".weight"].subarray(i * d, i * d + d);
  }
  function translate(prompt) {
    const words = prompt.toLowerCase().match(new RegExp(spec.lex, "g")) || [];
    if (!words.length || words.length > 48)
      return { reason: "Use a prompt of 1 to 48 words." };
    const indices = words.map((w) => ids.get(/^\d+$/.test(w) ? "#" : w) ?? 1);
    const unknown = words.filter((w, i) => indices[i] === 1);
    const inputs = indices.map((id) => row("words", id));
    let h = new Float64Array(d);
    const left = inputs.map((a) => (h = gru("program.left", a, h)));
    h = new Float64Array(d);
    const right = inputs
      .slice()
      .reverse()
      .map((a) => (h = gru("program.right", a, h)))
      .reverse();
    const memory = left.map((v, i) => Float64Array.from([...v, ...right[i]]));
    const summary = Float64Array.from([...left.at(-1), ...right[0]]);
    const input = new Float64Array(3 * d),
      mix = new Float64Array(4 * d);
    input.set(summary, d);
    h = linear(summary, "program.begin").map(Math.tanh);
    let prev = 1,
      code = "",
      floor = 1,
      score = 0;
    const copied = [];
    for (let step = 0; step < 192; step++) {
      input.set(row("code", prev));
      h = gru("program.decoder", input, h);
      const query = linear(h, "program.query");
      const alignment = softmax(
        Float64Array.from(memory, (v) => dot(v, query) / Math.sqrt(2 * d)),
      );
      mix.set(h);
      mix.fill(0, 2 * d);
      memory.forEach((v, i) => {
        const a = alignment[i];
        for (let j = 0; j < v.length; j++) mix[j + 2 * d] += a * v[j];
      });
      const logits = linear(
        linear(mix, "program.mix").map(Math.tanh),
        "program.emit",
      );
      [prev] = top(logits, 1);
      const prob = softmax(logits)[prev];
      floor = Math.min(floor, prob);
      score += Math.log(prob);
      if (prev === 0) {
        if (!code)
          return {
            reason:
              "The neural translator declined this request. Try a numeric list operation or an expression in x and y.",
          };
        const digits = words.flatMap((w, i) => (/^\d+$/.test(w) ? [i] : []));
        const unbound = digits.some((i) => !copied.includes(i));
        const warnings = [];
        const unsupported = words.filter((w) =>
          spec.negative_only?.includes(w),
        );
        if (unsupported.length)
          warnings.push(
            "Seen only in declined training prompts: " +
              [...new Set(unsupported)].slice(0, 6).join(", "),
          );
        if (unknown.length)
          warnings.push(
            "Unfamiliar words: " + [...new Set(unknown)].slice(0, 6).join(", "),
          );
        if (unbound) warnings.push("A number in your request was not copied");
        if (floor < 0.94) warnings.push("Uncertain token choice");
        if (
          /[^a-zA-Z0-9\s,.?!()'’]|[0-9]\.[0-9]/.test(
            prompt.replace(/\bk-th\b/gi, "kth"),
          )
        )
          warnings.push("The input tokenizer ignores symbols");
        const trace =
          step +
          " tokens · " +
          copied.length +
          " numerical copies · " +
          (warnings.length ? warnings.join(". ") + ". " : "") +
          "No examples or repairs used. Check the output.";
        return {
          code,
          length: step,
          translated: true,
          lessons: 0,
          unknown,
          copied,
          floor,
          mean: Math.exp(score / (step + 1)),
          warnings,
          trace,
        };
      }
      if (prev === 1)
        return { reason: "The decoder predicted a start symbol mid-program." };
      if (prev === 2) {
        const [i] = top(alignment, 1);
        if (!/^\d+$/.test(words[i]))
          return { reason: "A numerical pointer missed its source." };
        floor = Math.min(floor, alignment[i]);
        copied.push(i);
        code += words[i];
      } else code += spec.tokens[prev];
    }
    return { reason: "The decoder reached its length limit." };
  }
  return translate;
}
if (typeof module !== "undefined") module.exports = programWriter;
