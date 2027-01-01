// Structured integer constraints. Prompt text is never interpolated as Python.
function rangeDraft(q, model) {
  if (
    !model ||
    /["'“”‘’]|:\/\/|\bsolve\s*\(|\b(?:to|through|until)\s+n\b/i.test(q)
  )
    return null;
  let text = q
    .toLowerCase()
    .replace(/[−]/g, "-")
    .replace(/(\d)\s*(?:[-–—]|\.\.)\s*(?=-?\d)/g, "$1 to ");
  if (
    !/\b(?:print|prints|printing|loop|count|countdown|display|show|output|sum|list|range|iterate)\b/.test(
      text,
    ) ||
    !/\d/.test(text)
  )
    return null;
  if (
    !/\b(?:loop|countdown|range|from|through|between|until|upto|ending|start|starting|down|to\s+-?\d+|before\s+-?\d+)\b/.test(
      text,
    )
  )
    return null;
  if (
    !/\b(?:loop|countdown|range)\b/.test(text) &&
    !/\b(?:from|through|between|until|upto|to|before|at|with)\s+-?\d+/.test(
      text,
    )
  )
    return null;
  if (
    /\b(?:matrix|column|row|array|elements?|items?|values? by|indices)\b/.test(
      text,
    ) &&
    !/\b(?:loop|print|display|output)\b/.test(text)
  )
    return null;
  const fail = (reason) => ({ reason });
  const unclear =
    "Specify an integer range, for example “print from 2 to 20 by 3”.";
  if (/\d\.\d|\d[a-z]|[+*/=<>]|[a-z]\d/.test(text)) return fail(unclear);
  const words = text.match(/-?\d+|[a-z]+/g) || [];
  const tokens = words
    .map((v, i) => ({ v, i }))
    .filter((t) => /^-?\d+$/.test(t.v));
  if (!tokens.length) return null;
  if (tokens.length === 1 && /\b(?:times|repeat)\b/.test(text))
    return fail(unclear);
  if (
    tokens.length === 1 &&
    !/\b(?:countdown|from|through|until|upto|to|at|before|range)\b/.test(text)
  )
    return null;
  const allowed = new Set(
    "a an the and of all each every number numbers value values integer integers i for while loop in using use make write generate program python script code that which should it this please can you create need want me give simple is be must will with at on as let out print prints printing count countdown counting down up display show output sum total list range iterate inclusive inclusively exclusive exclusively include including endpoint both ends even odd only square squares squared cube cubes cubed double triple first last but not do stop end terminate goes runs run starts start beginning begin ends terminates step to from by increments increment steps size go then".split(
      " ",
    ),
  );
  for (const f of model.features) allowed.add(f.slice(1));
  const unknown = words.filter((w) => /^[a-z]/.test(w) && !allowed.has(w));
  if (unknown.length)
    return fail(
      "I can’t verify the requirement “" +
        unknown[0] +
        "” in this range. Try a simpler description.",
    );
  const slots = {},
    bind = (role, n) => {
      if (slots[role] !== undefined && slots[role] !== n) return false;
      slots[role] = n;
      return true;
    };
  const roleAt = (i) => {
    const inputs = words
      .slice(Math.max(0, i - 3), i)
      .reverse()
      .map((v, j) => model.features.indexOf(j + v))
      .filter((j) => j >= 0);
    const scores = model.bias.map((b, k) =>
      inputs.reduce((s, j) => s + model.weights[k][j], b),
    );
    return model.roles[scores.indexOf(Math.max(...scores))];
  };
  for (const { v, i } of tokens) {
    const n = Number(v);
    if (!Number.isSafeInteger(n) || Math.abs(n) > 1000000)
      return fail("Use integer bounds up to one million in magnitude.");
    let role = roleAt(i);
    if (
      /^(to|through|until|upto|before)$/.test(words[i + 1]) ||
      (words[i + 1] === "down" && words[i + 2] === "to")
    )
      role = "start";
    else if (words[i - 1] === "and" && !words.includes("between"))
      return fail(unclear);
    else if (!model.features.includes("0" + words[i - 1]) || role === "other") {
      if (tokens.length === 1 && words.includes("countdown")) role = "start";
      else return fail(unclear);
    }
    if (!bind(role, n))
      return fail(
        "Conflicting " + role + " values. Give one " + role + " for this loop.",
      );
  }
  const down = /\b(down|countdown|decrement)\b/.test(text);
  if (slots.end === undefined && down && slots.start !== undefined)
    slots.end = 0;
  if (slots.end === undefined) return fail(unclear);
  if (slots.start === undefined && down)
    return fail("Specify where the countdown starts.");
  const start = slots.start ?? 1,
    end = slots.end;
  if (words.includes("while") && /\bfor loop\b/.test(text))
    return fail("Choose either a for loop or a while loop.");
  if (
    /\b(?:skip|except|omit|exclude|skipping|without)\b/.test(text) &&
    slots.skip === undefined
  )
    return fail("Specify one integer to skip.");
  if (
    /\b(?:step|stride|steps|increments|intervals)\b/.test(text) &&
    slots.step === undefined
  )
    return fail("Specify the step size.");
  const direction = down || end < start ? -1 : 1;
  const step =
    slots.step == null
      ? direction
      : slots.step < 0
        ? slots.step
        : slots.step * direction;
  if (
    !step ||
    (end - start) * step < 0 ||
    (/\bup\b/.test(text) && direction < 0)
  )
    return fail(
      "The direction or step contradicts the bounds. Give a nonzero step toward the endpoint.",
    );
  const exclusive = /\b(exclusive|exclusively|before|not including)\b/.test(
    text,
  );
  if (exclusive && /\b(inclusive|inclusively)\b/.test(text))
    return fail("Choose either an inclusive or an exclusive endpoint.");
  const even = words.includes("even"),
    odd = words.includes("odd");
  if (
    (even && odd) ||
    slots.divisor === 0 ||
    (slots.divisor != null && (even || odd))
  )
    return fail("Give one compatible filter with a nonzero divisor.");
  const mod = slots.divisor ?? (even || odd ? 2 : null);
  const ops = words.filter((t) =>
    /^(squares?|squared|cubes?|cubed|double|triple)$/.test(t),
  );
  if (
    ops.length > 1 ||
    /\bnot\b(?! including)/.test(text) ||
    /\b(?:add|minus|multiply|power|plus|repeat|times|wait|exactly)\b/.test(text)
  )
    return fail(
      "I can’t verify every operation in that request. Use one transformation per range.",
    );
  const transform = ops[0] || "",
    aggregate = /\b(sum|total)\b/.test(text),
    useWhile = words.includes("while");
  const spec = {
    start,
    end,
    step,
    exclusive,
    mod,
    odd,
    skip: slots.skip,
    transform,
    aggregate,
    useWhile,
  };
  // Reference semantics use a count and direct indexing, independent of range(stop).
  const distance = Math.abs(end - start),
    stride = Math.abs(step);
  const count = exclusive
    ? Math.ceil(distance / stride)
    : Math.floor(distance / stride) + 1;
  if (count > 1000) return fail("Limit the local check to 1,000 iterations.");
  const expected = [];
  for (let k = 0; k < count; k++) {
    const x = start + k * step;
    if (x === spec.skip || (mod != null && (odd ? x % 2 === 0 : x % mod !== 0)))
      continue;
    const y = transform.startsWith("square")
      ? x * x
      : transform.startsWith("cube")
        ? x * x * x
        : transform === "double"
          ? 2 * x
          : transform === "triple"
            ? 3 * x
            : x;
    if (!Number.isSafeInteger(y))
      return fail("Use smaller values for exact verification.");
    expected.push(y);
  }
  let sum = 0;
  if (aggregate)
    for (const x of expected) {
      sum += x;
      if (!Number.isSafeInteger(sum))
        return fail("The sum is too large to verify exactly.");
    }
  const stdout = (aggregate ? [sum] : expected).join("\n");
  if (stdout.length >= 4096)
    return fail(
      "The output exceeds the local runner limit. Shorten the range.",
    );
  const trace = [
    "Start " + start + (slots.start === undefined ? " (assumed)" : ""),
    "end " + end + (exclusive ? " exclusive" : " inclusive"),
    "step " + step,
    mod != null ? (odd ? "odd" : "multiples of " + mod) : "",
    spec.skip != null ? "skip " + spec.skip : "",
    transform,
    aggregate ? "sum" : "",
    expected.length + " selected",
  ]
    .filter(Boolean)
    .join(" · ");
  const code = emitRange(spec);
  return { code, spec, stdout, trace };
}
function emitRange(s, alternate = false) {
  const {
    start,
    end,
    step,
    exclusive,
    mod,
    odd,
    skip,
    transform,
    aggregate,
    useWhile,
  } = s;
  const stop = end + (exclusive ? 0 : Math.sign(step));
  const lines = aggregate ? ["total = 0"] : [];
  const count = exclusive
    ? Math.ceil(Math.abs(end - start) / Math.abs(step))
    : Math.floor(Math.abs(end - start) / Math.abs(step)) + 1;
  if (alternate) {
    if (useWhile) lines.push("k = 0", "while k < " + count + ":");
    else lines.push("for k in range(" + count + "):");
    lines.push("    i = " + start + " + k * " + step);
  } else if (useWhile) {
    lines.push(
      "i = " + start,
      "while i " +
        (step > 0 ? "<" : ">") +
        (exclusive ? "" : "=") +
        " " +
        end +
        ":",
    );
  } else {
    const limit = stop;
    lines.push(
      "for i in range(" +
        start +
        ", " +
        limit +
        (step === 1 ? "" : ", " + step) +
        "):",
    );
  }
  const tests = [];
  if (mod != null) tests.push("i % " + mod + (odd ? " != 0" : " == 0"));
  if (skip != null) tests.push("i != " + skip);
  if (tests.length) lines.push("    if " + tests.join(" and ") + ":");
  const expr = /^square/.test(transform)
    ? "i ** 2"
    : /^cube/.test(transform)
      ? "i ** 3"
      : transform === "double"
        ? "i * 2"
        : transform === "triple"
          ? "i * 3"
          : "i";
  lines.push(
    (tests.length ? "        " : "    ") +
      (aggregate ? "total += " + expr : "print(" + expr + ")"),
  );
  if (useWhile) lines.push(alternate ? "    k += 1" : "    i += " + step);
  if (aggregate) lines.push("print(total)");
  return lines.join("\n") + "\n";
}
function wrapRange(code) {
  return (
    "def solve():\n" +
    code
      .trimEnd()
      .split("\n")
      .map((line) => "    " + line)
      .join("\n") +
    "\n"
  );
}
function* rangeCandidates(r, current) {
  const seen = new Set();
  for (const source of [current, emitRange(r.spec), emitRange(r.spec, true)]) {
    if (!source.trim() || seen.has(source)) continue;
    seen.add(source);
    yield [{ code: wrapRange(source), source }];
  }
}
if (typeof module !== "undefined")
  module.exports = { rangeDraft, emitRange, rangeCandidates, wrapRange };

// Bottom-up synthesis over scalar examples. Observationally equivalent
// expressions share one entry. No user-provided expression is evaluated.
function synthesize(rows) {
  return synthesizeExpression(rows, false);
}
function contrastSynthesis(rows) {
  return synthesizeExpression(rows, true);
}
function synthesizeExpression(rows, contrast) {
  if (rows.length < 3 || rows.length > 5) return null;
  const arity = rows[0].args.length;
  const valid = (x) => Number.isSafeInteger(x) && Math.abs(x) <= 1000000;
  if (
    arity < 1 ||
    arity > 2 ||
    rows.some(
      (t) => t.args.length !== arity || !t.args.every(valid) || !valid(t.want),
    )
  )
    return null;
  if (new Set(rows.map((t) => JSON.stringify(t.args))).size < 3) return null;
  const target = rows.map((t) => t.want).join(",");
  // In the contrast pass, retain expressions that tie on the examples
  // but have different predictions at a small set of unseen inputs.
  const probes = contrast
    ? arity === 1
      ? [[-1], [-3], [0], [5], [9]]
      : [
          [-1, 2],
          [2, -1],
          [0, 1],
          [1, 0],
          [3, 3],
        ]
    : [];
  const observations = rows.concat(probes.map((args) => ({ args })));
  let reference = null;
  const seen = new Set(),
    layers = Array.from({ length: 8 }, () => []);
  const names = ["x", "y"].slice(0, arity);
  let answer = null,
    budget = 60000;
  function add(cost, expr, values) {
    if (!values.every(valid)) return;
    const key = values.join(",");
    if (seen.has(key)) return;
    seen.add(key);
    if (values.slice(0, rows.length).join(",") === target) {
      const code =
        "def solve(" + names.join(", ") + "):\n    return " + expr + "\n";
      if (!contrast) answer = code;
      else if (!reference) reference = { code, values };
      else {
        const i = values.findIndex((v, j) => v !== reference.values[j]);
        if (i >= rows.length)
          answer = {
            code: reference.code,
            args: probes[i - rows.length],
            first: reference.values[i],
            second: values[i],
          };
      }
    }
    layers[cost].push({ expr, values });
  }
  names.forEach((name, i) =>
    add(
      1,
      name,
      observations.map((t) => t.args[i]),
    ),
  );
  for (const n of [0, 1, 2, 3, 4, 5, 10])
    add(
      1,
      String(n),
      observations.map(() => n),
    );
  for (let size = 2; size <= 7 && !answer; size++) {
    for (const a of layers[size - 1]) {
      add(size, "abs(" + a.expr + ")", a.values.map(Math.abs));
      if (answer) return answer;
    }
    for (let i = 1; i < size - 1; i++)
      for (const a of layers[i])
        for (const b of layers[size - i - 1]) {
          for (const op of ["+", "-", "*"]) {
            if (op !== "-" && a.expr > b.expr) continue;
            if (--budget < 0) return null;
            add(
              size,
              "(" + a.expr + " " + op + " " + b.expr + ")",
              a.values.map((x, k) =>
                op === "+"
                  ? x + b.values[k]
                  : op === "-"
                    ? x - b.values[k]
                    : x * b.values[k],
              ),
            );
            if (answer) return answer;
          }
        }
  }
  return answer;
}
if (typeof module !== "undefined")
  Object.assign(module.exports, { synthesize, contrastSynthesis });
