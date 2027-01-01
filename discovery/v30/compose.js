// Keep the editor's executable subset separate from natural-language requests.
function quotedPrint(request) {
  const match =
    /^(?:print|display|output)\b\s*(?:the\s+(?:text|string|message)\s+)?(\()? *("(?:[^"\\\r\n]|\\[^\r\n])*"|'(?:[^'\\\r\n]|\\[^\r\n])*'|“[^”\r\n]*”|‘[^’\r\n]*’) *(\))?[.!]?$/i.exec(
      request.trim(),
    );
  if (!match || Boolean(match[1]) !== Boolean(match[3])) return null;
  const token = match[2];
  const literal = /^[“‘]/.test(token)
    ? JSON.stringify(token.slice(1, -1))
    : token;
  return { code: "print(" + literal + ")\n", literal: true };
}

function literalPrint(request) {
  const body = request
    .trim()
    .replace(/^(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?/i, "")
    .replace(
      /^(?:write|make|create|generate|give\s+me)\s+(?:(?:me|a|an|the|simple|short|python3?)\s+)*(?:program|script|code)\s+(?:in\s+python3?\s+)?(?:(?:that|which|to|for)\s+)?/i,
      "",
    )
    .replace(/^(prints|displays|outputs)\b/i, (verb) => verb.slice(0, -1));
  const quoted = quotedPrint(body);
  if (quoted) return quoted;

  const match = /^(?:print|display|output)\s+(.+)$/i.exec(body);
  if (!match) return null;
  const text = match[1]
    .trim()
    .replace(/\s+in\s+python3?\.?$/i, "")
    .replace(/\.$/, "");
  // Bare messages are ambiguous. Leave computations, expressions and
  // workflows to the neural writer. Quotes explicitly override this choice.
  if (
    !/^[\p{L}][\p{L}\p{M} ,!?’'-]*$/u.test(text) ||
    /['’]$/.test(text) ||
    /\b(?:then|times|twice|thrice|repeat|loop|each|every|from|through|range|until|input|output|variable|values?|numbers?|integers?|digits?|list|array|matrix|rows?|columns?|sum|total|product|difference|average|mean|count|length|size|greater|less|squares?|cubes?|multiples?|even|odd|prime|fibonacci|factorial|pattern|table|sorted|reverse|first|last|largest|smallest|maximum|minimum|result|data|n|x|i)\b/i.test(
      text,
    )
  )
    return null;
  return {
    code: "print(" + JSON.stringify(text) + ")\n",
    literal: true,
    inferred: true,
  };
}
// Decode each explicitly requested operation with the same neural writer.
// Restrict joining to straight-line unary functions. No test values enter here.
function workflowParts(q) {
  const parts = q
    .split(/\bthen\b|;|\n+/i)
    .map((s) => s.trim().replace(/,$/, "").trim());
  return parts.length >= 2 && parts.length <= 6 && parts.every(Boolean)
    ? parts
    : [];
}
function joinDrafts(drafts) {
  const lines = ["def solve(data):"];
  for (const [i, draft] of drafts.entries()) {
    if (!draft || /[;#\\]/.test(draft.code)) return null;
    const body = draft.code.trimEnd().split("\n");
    const match = /^def solve\(([a-zA-Z_]\w*)\):$/.exec(body.shift());
    const result = /^    return (.+)$/.exec(body.pop() || "");
    if (!match || !result || !body.every((line) => /^    v = .+/.test(line)))
      return null;
    if (match[1] !== "data") lines.push("    " + match[1] + " = data");
    lines.push(...body);
    lines.push(
      (i === drafts.length - 1 ? "    return " : "    data = ") + result[1],
    );
  }
  const code = lines.join("\n") + "\n";
  return code.length <= 4500 ? code : null;
}
function compose(net, parts, lessons, width = 1) {
  if (!parts.length) return [];
  const local = lessons.filter((m) => !workflowParts(m.prompt).length);
  const choices = parts.map((part) => net.decode(part, width, local));
  const results = new Map();
  function combine(drafts) {
    const code = joinDrafts(drafts);
    if (code && !results.has(code))
      results.set(code, {
        code,
        steps: drafts.length,
        lessons: drafts.reduce((n, d) => n + d.lessons, 0),
      });
  }
  const best = choices.map((row) => row[0]);
  combine(best);
  // Vary one instruction at a time, keeping the other predictions fixed.
  for (let k = 1; k < width; k++)
    for (const [i, row] of choices.entries())
      if (row[k]) combine(best.map((d, j) => (i === j ? row[k] : d)));
  return [...results.values()];
}
function firstDraft(net, q, lessons = []) {
  const output = literalPrint(q);
  if (output) return output;
  const parts = workflowParts(q);
  // A single-step lesson may guide its step, never replace an entire workflow.
  const whole = lessons.filter(
    (m) => workflowParts(m.prompt).length === parts.length,
  );
  const direct = net.decode(q, 1, whole)[0];
  // Preserve native matrix pipelines. Individual row/column instructions
  // can lose their input shape when removed from the full request.
  const matrix = /\b(?:matrix|rows?|columns?|2d)\b/i.test(q);
  if (!parts.length || direct?.lessons || (matrix && direct)) return direct;
  return compose(net, parts, lessons)[0] || direct;
}
// Lazy batches. Only expand the search when the previous batch failed its tests.
function* searchDrafts(net, q, lessons, current, edit) {
  const seen = new Set();
  function unique(rows) {
    return rows.filter(({ code }) => {
      if (!code || seen.has(code) || code.length > 4500) return false;
      seen.add(code);
      return true;
    });
  }
  yield [{ code: current, origin: "Current draft" }];
  seen.add(current);
  const parts = workflowParts(q);
  const whole = lessons.filter(
    (m) => workflowParts(m.prompt).length === parts.length,
  );
  const neural = net
    .decode(q, 4, whole)
    .map((d) => ({ code: d.code, origin: "Alternate neural draft" }));
  const alternate = unique([
    ...neural,
    ...compose(net, parts, lessons, 2).map((d) => ({
      code: d.code,
      origin: "Composed neural steps",
    })),
  ]);
  if (alternate.length) yield alternate;
  const changes = unique(
    edit(current).map((code) => ({ code, origin: "Rule-based edit" })),
  );
  if (changes.length) yield changes;
}
if (typeof module !== "undefined")
  module.exports = {
    literalPrint,
    workflowParts,
    joinDrafts,
    compose,
    firstDraft,
    searchDrafts,
  };
