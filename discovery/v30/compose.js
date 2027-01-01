// Validate the edited Python statement only. Requests go through the writer.
function quotedPrint(request) {
  if (
    !/^print\s*\(\s*("(?:[^"\\\r\n]|\\[^\r\n])*"|'(?:[^'\\\r\n]|\\[^\r\n])*')\s*\)$/.test(
      request.trim(),
    )
  )
    return null;
  return { code: request.trim() + "\n" };
}

function drafts(net, q, width, lessons, linked = false) {
  const rows = net.decode(q, width, lessons);
  if (rows[0]?.lessons) return rows;
  const route = net.retrieve?.(q);
  const instruction = net.instruct?.(q);
  const semantic =
    !(route?.message && instruction?.literal) &&
    !route?.script &&
    (linked || !route?.reason)
      ? net.semantic?.(q, linked ? 0.75 : 0.9)
      : null;
  if (route?.reason && !semantic) return [{ reason: route.reason }];
  if (route?.script) return [route.script];
  const extra = semantic || instruction;
  if (extra?.literal && route && !route.message)
    return [
      {
        reason:
          "I couldn’t identify the requested action. Describe a specific operation and its input.",
      },
    ];
  return extra
    ? [extra, ...rows.filter((r) => r.code !== extra.code)].slice(0, width)
    : rows;
}
// Decode each explicitly requested operation with the same neural writer.
// Restrict joining to straight-line unary functions. No test values enter here.
function workflowParts(q) {
  const parts = q
    .split(
      /(https?:\/\/[^\s"\x27]+|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|“[^”]*”|‘[^’]*’)/gi,
    )
    .reduce(
      (out, chunk, i) => {
        const pieces = i % 2 ? [chunk] : chunk.split(/\bthen\b|;|\n+/i);
        out[out.length - 1] += pieces.shift();
        return out.concat(pieces);
      },
      [""],
    )
    .map((s) => s.trim().replace(/,$/, "").trim());
  return parts.length >= 2 && parts.length <= 6 && parts.every(Boolean)
    ? parts
    : [];
}
function joinDrafts(drafts) {
  const lines = ["def solve(data):"];
  for (const [i, draft] of drafts.entries()) {
    if (!draft?.code || /[;#\\]/.test(draft.code)) return null;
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
  const choices = parts.map((part) => drafts(net, part, width, local, true));
  const blocked = choices.find(
    (row) => row[0]?.reason || row[0]?.desktop || row[0]?.literal,
  );
  if (blocked && choices.every((row) => row[0]?.desktop)) {
    const scripts = choices.map((row) => row[0]);
    return [
      {
        desktop: true,
        api: scripts.map((r) => r.api).join(" → "),
        code: scripts.map((r) => r.code).join("\n"),
        lessons: 0,
        steps: scripts.length,
      },
    ];
  }
  if (blocked)
    return [
      {
        reason:
          blocked[0].reason ||
          "Use desktop actions together or generate the function separately.",
      },
    ];
  const results = new Map();
  function combine(drafts) {
    const code = joinDrafts(drafts);
    if (code && !results.has(code))
      results.set(code, {
        code,
        steps: drafts.length,
        semantic: drafts.some((d) => d.semantic),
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
// Treat order words as links only when both sides describe operations.
// In particular "truncate after three" is a single clause.
function sequence(net, q) {
  let parts = workflowParts(q),
    link = "then";
  if (!parts.length && net.order && !/["'“”‘’:\n;]/.test(q)) {
    const fragments = q.split(/\s+(before|after|followed by|preceded by)\s+/i);
    const relations = fragments
      .filter((_, i) => i % 2)
      .map((t) => t.toLowerCase());
    const clauses = fragments.filter((_, i) => !(i % 2)).map((t) => t.trim());
    if (
      relations.length &&
      clauses.length <= 6 &&
      clauses.every(
        (t) =>
          net.meaning?.(t)?.confidence >= 0.5 ||
          (net.meaning &&
            net.instruct?.(t)?.code.startsWith("def solve(data)")),
      )
    ) {
      if (new Set(relations).size !== 1)
        return {
          parts: [],
          reason: "Use one ordering connector per workflow.",
        };
      link = relations[0];
      parts = clauses;
    }
  }
  const order = parts.length ? net.order?.(parts, link) : null;
  return { parts: order ? order.map((i) => parts[i]) : parts, order };
}
function firstDraft(net, q, lessons = []) {
  if (net.binding && !lessons.some((m) => m.prompt === q)) {
    const parse =
      typeof rangeDraft === "function"
        ? rangeDraft
        : require("./constraints").rangeDraft;
    const bounded = parse(q, net.binding);
    if (bounded) return bounded;
  }
  const { parts, order, reason } = sequence(net, q);
  if (reason) return { reason };
  // A single-step lesson may guide its step, never replace an entire workflow.
  const whole = lessons.filter(
    (m) => sequence(net, m.prompt).parts.length === parts.length,
  );
  if (!parts.length) return drafts(net, q, 1, whole)[0];
  const direct = net.decode(q, 1, whole)[0];
  if (/\bsolve\s*\(/.test(q)) return direct;
  // Preserve native matrix pipelines. Individual row/column instructions
  // can lose their input shape when removed from the full request.
  const matrix = /\b(?:matrix|rows?|columns?|2d)\b/i.test(q);
  if (!parts.length || direct?.lessons || (matrix && direct)) return direct;
  const result = compose(net, parts, lessons)[0];
  return result && order && result.steps && !result.desktop
    ? { ...result, order, execution: parts }
    : result || direct;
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
  const { parts } = sequence(net, q);
  const whole = lessons.filter(
    (m) => sequence(net, m.prompt).parts.length === parts.length,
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
    workflowParts,
    joinDrafts,
    compose,
    firstDraft,
    searchDrafts,
  };
