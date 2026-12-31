// Input normalization and safety checks operate on prompts and model
// predictions only. No Python function is constructed here.
function normalizeRequest(raw) {
  let q = raw
    .trim()
    .replace(/\s+/g, " ")
    .replace(/[?.]$/, "")
    .replaceAll("−", "-")
    .replaceAll("≥", ">=")
    .replaceAll("≤", "<=")
    .replaceAll("≠", "!=");
  if (/@[123]@/.test(q)) throw Error("Reserved literal marker in prompt.");
  const loop = /\bwhile\s+loop\b/i.test(q);
  const bounds = q.match(/\bfrom\s+(-?\d+)\s+to\s+(-?\d+)\b/i);
  if (loop && bounds) {
    if (!/\b(?:ascending|descending)\b/i.test(q))
      q += Number(bounds[1]) > Number(bounds[2]) ? " descending" : " ascending";
    return q.toLowerCase();
  }
  q = q
    .replace(/^return true if /i, "check if ")
    .replace(/^write (?:a )?(?:python )?function (?:to |that (?:will )?)/i, "")
    .replace(/^returns /i, "return ")
    .replace(/^please /i, "")
    .replace(
      /\b(?:multiply (?:each |them )?by 2|times 2)(?= then |$)/gi,
      "double them",
    )
    .replace(/\b(?:then )?sum (?:the )?rest$/i, "then sum them")
    .replace(/\s*(>=|<=|!=|==|>|<)\s*/g, " $1 ")
    .replace(/\b([abxy])\s*([+*/%\-]|\*\*|\/\/)\s*(?=[abxy]\b|\d)/g, "$1 $2 ");
  return q.toLowerCase().trim();
}
function requestRoute(q) {
  q = q.replace(/->/g, " then ");
  const symbolic =
    /(?:[<>]|==|!=|[-−]\d|\d\.\d|[≥≤≠]|\b[abxy]\s*[-+*/%])/i.test(q);
  const expression = /\b(?:left|right)\s*[-+*/%]/i.test(q);
  const list =
    /\b(?:values|numbers)\s+(?:above|below|at least|at most|equal to|not equal to)\s+-?\d/i.test(
      q,
    ) &&
    !/then (?:take first|multiply (?:them )?by (?!2\b)|remove|add|subtract|reverse|divide|skip)/i.test(
      q,
    );
  return {
    required: symbolic || expression,
    preferred: symbolic || expression || list,
  };
}
function validateDraft(prompt, code) {
  const operators = (s) => s.match(/>=|<=|==|!=|>|</g) || [];
  for (const op of operators(prompt)) {
    if (!operators(code).includes(op))
      throw Error(
        "The prediction lost a comparison operator. Try a simpler expression.",
      );
  }
  const numbers = prompt.match(/(?<![\w.])-?\d+(?:\.\d+)?(?!\w)/g) || [];
  const outputs = code.match(/(?<![\w.])-?\d+(?:\.\d+)?(?!\w)/g) || [];
  if (numbers.some((n) => !outputs.includes(n)))
    throw Error(
      "A number or sign changed during generation. Try a simpler request.",
    );
  if (/\bwhile loop\b/.test(prompt)) {
    if (
      !/^i = -?\d+\nwhile i (?:<=|>=) -?\d+:\n    print\(i\)\n    i [+-]= 1\n?$/.test(
        code,
      ) ||
      code.includes("<=") !== code.includes("+=") ||
      code.includes(">=") !== prompt.endsWith(" descending") ||
      outputs[0] !== numbers[0] ||
      outputs[1] !== numbers[1]
    )
      throw Error("A loop bound or increment could not be verified.");
  } else {
    const signature = code.match(/^def solve\(([^)]*)\):\n    return (.+)\n?$/);
    if (!signature)
      throw Error("The model did not generate a complete function.");
    const params = signature[1].split(", ");
    const rhs = signature[2];
    if (params.includes("values") && !rhs.includes("for x in values"))
      throw Error("Incomplete collection expression.");
    if (params.includes("values")) {
      const checks = [
        [/\b(?:square|squares)\b/, /x \* x/],
        [/\b(?:cube|cubes)\b/, /x \*\* 3/],
        [/\b(?:double|doubled)\b/, /2 \* x/],
        [/\bsum\b/, /^sum\(/],
        [/\bsort\b/, /^sorted\(/],
        [/\babove\b/, /if x > /],
        [/\bbelow\b/, /if x < /],
        [/\bat least\b/, /if x >= /],
        [/\bat most\b/, /if x <= /],
      ];
      if (
        checks.some(
          ([requested, generated]) =>
            requested.test(prompt) && !generated.test(rhs),
        )
      )
        throw Error(
          "A requested operation is missing. Simplify the request or split the steps.",
        );
      if (
        /\b(?:multiply|divide|subtract|add|reverse|remove|skip|first|last|modulo|even|odd)\b/.test(
          prompt,
        )
      )
        throw Error("Could not verify all list operations.");
    }
    for (const w of rhs.match(/[A-Za-z_]+/g) || []) {
      if (
        !params.includes(w) &&
        ![
          "for",
          "in",
          "if",
          "sum",
          "abs",
          "max",
          "min",
          "default",
          "None",
          "sorted",
        ].includes(w) &&
        !(w === "x" && rhs.includes("for x in values"))
      )
        throw Error("An output variable has no definition.");
    }
    const expr = prompt.match(
      /\b(a|b|x|y|left|right)\s*(\*\*|\/\/|[+\-*/%]|>=|<=|==|!=|>|<)\s*(a|b|x|y|left|right|-?\d+(?:\.\d+)?)$/,
    );
    if (
      expr &&
      !/\b(?:values|keep|numbers|sum|squares|cubes)\b/.test(prompt) &&
      rhs.replaceAll(" ", "") !== expr[0].replaceAll(" ", "")
    )
      throw Error(
        "The generated expression differs from the requested operands.",
      );
  }
}
function connectedDraft(q, feedback = "") {
  const prompt = normalizeRequest(q);
  const r = transformer.write(prompt, feedback);
  validateDraft(prompt, r.source);
  if (
    /\b(?:java|javascript|typescript|ruby|php|golang|rust|swift|html)\b/i.test(
      prompt,
    )
  )
    throw Error("Only Python is supported.");
  if (!r.trace.length || r.worst < 0.14)
    throw Error(
      "Uncertain prediction. Try one short comparison, loop or list operation.",
    );
  const words = prompt.split(" ");
  return {
    ...r,
    name: "connected",
    syntax: true,
    weak: r.worst < 0.64,
    terms: words,
    known: words,
    fit: 0,
    ranked: [{ p: r.worst }],
    reviewed: 1,
    sim: 1,
    prompt,
    feedback,
  };
}
function draftsFor(q) {
  const route = requestRoute(q);
  if (route.preferred || forceConnected()) {
    try {
      return [connectedDraft(q)];
    } catch (e) {
      if (route.required || forceConnected()) throw e;
    }
  }
  return rankByArguments(q, writer.review(q));
}
function* alternatives(q, cases, results) {
  if (activeModel === "connected") {
    const i = results.findIndex((r) => !r.ok && !r.error);
    const bad = source.match(/if x (>=|<=|!=|==|>|<) /);
    if (
      i >= 0 &&
      bad &&
      cases[i].args.length === 1 &&
      Array.isArray(cases[i].args[0])
    ) {
      const fmt = (v) => JSON.stringify(v).replaceAll(",", ", ");
      const feedback =
        "\nfailed " +
        bad[1] +
        " on " +
        fmt(cases[i].args[0]) +
        " got " +
        fmt(results[i].value) +
        " expected " +
        fmt(cases[i].expected);
      try {
        yield connectedDraft(q, feedback);
      } catch {
        /* Keep the displayed draft when repair fails. */
      }
    }
    return;
  }
  yield* writer.candidates(q);
}
// Arity is weak evidence. Keep all regular drafts and adjust ranking only.
function rankByArguments(q, candidates) {
  const tokens = q.toLowerCase().match(/[a-z]+|[0-9]+/g) || [];
  const features = new Set([
    ...tokens,
    ...tokens.slice(1).map((v, i) => tokens[i] + " " + v),
  ]);
  const logits = arityModel.bias.slice();
  for (const key of features) {
    if (!Object.hasOwn(arityModel.w, key)) continue;
    arityModel.w[key].forEach((v, i) => (logits[i] += v));
  }
  const max = Math.max(...logits);
  function score(r) {
    const m = /^def \w+\(([^)]*)\)/m.exec(r.source);
    if (!m || m[1].includes("*")) return r.score;
    const count = m[1]
      .split(",")
      .filter((t) => t.trim() && !t.includes("=")).length;
    const index = arityModel.classes.indexOf(count);
    return (
      r.score + (index < 0 ? 0 : 0.045 * Math.max(-4, logits[index] - max))
    );
  }
  return candidates.sort((a, b) => score(b) - score(a));
}
