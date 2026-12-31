"use strict";
// The model only emits text. No user input or generated code is executed.
function createLab(data) {
  const { decoder: d, routes, digits } = data,
    stop = new Set(routes.stop);
  const vector = (n) => new Float64Array(n),
    relu = (x) => Math.max(0, x);
  function dot(a, b) {
    let y = 0;
    for (let i = 0; i < a.length; i++) y += a[i] * b[i];
    return y;
  }
  function layer(x, w, b, f) {
    const z = vector(w.length);
    for (let i = 0; i < z.length; i++) {
      let a = b[i] + dot(w[i], x);
      z[i] = f ? f(a) : a;
    }
    return z;
  }
  function arg(x, lo = 0, hi = x.length) {
    let best = lo;
    for (let i = lo + 1; i < hi; i++) if (x[i] > x[best]) best = i;
    return best - lo;
  }
  function fail(message) {
    throw new Error(message);
  }
  const cache = new Map(),
    w = digits.weights;
  function column(op, a, b, c) {
    const k = ((op * 10 + a) * 10 + b) * 10 + c;
    if (cache.has(k)) return cache.get(k);
    const x = vector(33);
    x[op] = x[3 + a] = x[13 + b] = x[23 + c] = 1;
    let y = layer(x, w["0.weight"], w["0.bias"], relu);
    y = layer(y, w["2.weight"], w["2.bias"], relu);
    y = layer(y, w["4.weight"], w["4.bias"]);
    const pair = [arg(y, 0, 10), arg(y, 10, 20)];
    cache.set(k, pair);
    return pair;
  }
  function integer(op, x, y, log) {
    if (x < 0n || y < 0n) fail("Expected unsigned operands.");
    if (op === 1 && x < y) return -integer(1, y, x, log);
    const a = [...String(x)].reverse().map(Number),
      b = [...String(y)].reverse().map(Number);
    let result = 0n;
    function digit(kind, u, v, c) {
      const pair = column(kind, u, v, c);
      log.count++;
      if (log.trace.length < 10)
        log.trace.push({
          op: kind,
          a: u,
          b: v,
          carry: c,
          digit: pair[0],
          next: pair[1],
        });
      return pair;
    }
    if (op === 2) {
      for (let j = 0; j < b.length; j++) {
        let c = 0,
          out = "";
        for (const u of a) {
          const pair = digit(2, u, b[j], c);
          out = String(pair[0]) + out;
          c = pair[1];
        }
        const part = BigInt(String(c) + out + "0".repeat(j));
        result = j === 0 ? part : integer(0, result, part, log);
      }
    } else {
      let out = "",
        c = 0;
      for (let i = 0; i < Math.max(a.length, b.length); i++) {
        const pair = digit(op, a[i] || 0, b[i] || 0, c);
        out = String(pair[0]) + out;
        c = pair[1];
      }
      result = BigInt(String(c) + out);
    }
    const check = op === 2 ? x * y : op === 1 ? x - y : x + y;
    if (result !== check)
      fail(
        "Neural arithmetic disagreed with exact verification. Answer withheld.",
      );
    return result;
  }
  const maps = {};
  for (const mode of ["code", "math"])
    maps[mode] = new Map(routes[mode].vocab.map((k, i) => [k, i]));
  function route(text, mode) {
    if (mode === "math") {
      text = text
        .toLowerCase()
        .replaceAll("%", " percent ")
        .replaceAll("percentage", "percent");
      const ix = text.search(/\bpercent\b/);
      if (ix >= 0)
        text +=
          " " +
          ["pctbefore", "pctfirst", "pctsecond"][
            Math.min(
              2,
              (text.slice(0, ix).match(/\d+(?:\.\d+)?/g) || []).length,
            )
          ];
    }
    const model = routes[mode],
      lookup = maps[mode];
    let words =
      text
        .toLowerCase()
        .replace(/_/g, " ")
        .replace(/\d+(?:\.\d+)?/g, "#")
        .match(/[a-z]+|#|%/g) || [];
    if (mode === "code") words = words.filter((w) => w !== "#" && !stop.has(w));
    const features = [
      ...words,
      ...words.slice(1).map((v, i) => words[i] + " " + v),
      ...words.filter((w) => w.length > 5).map((w) => "~" + w.slice(0, 5)),
    ];
    let x = vector(96);
    for (const f of features) {
      let ix = lookup.get(f);
      if (ix === undefined) continue;
      let e = model.embedding[ix];
      for (let i = 0; i < x.length; i++) x[i] += e[i];
    }
    const z = layer(x.map(Math.tanh), model.weight, model.bias);
    const scale = 17 / (Math.sqrt(dot(z, z)) || 1);
    const scores = model.keys
      .map((v, i) => ({ i, key: model.labels[i], logit: dot(z, v) * scale }))
      .sort((a, b) => b.logit - a.logit);
    const p =
      1 / scores.reduce((s, v) => s + Math.exp(v.logit - scores[0].logit), 0);
    const known = words.filter(
      (w) => lookup.has(w) || lookup.has("~" + w.slice(0, 5)),
    );
    return {
      ...scores[0],
      p,
      known,
      words,
      other: scores.slice(1, 3).map((v) => v.key),
    };
  }
  const codeCache = new Map();
  function decode(i) {
    if (codeCache.has(i)) return codeCache.get(i);
    const weights = d.weights,
      z = d.context[i],
      pos = weights["pos.weight"],
      prev = weights["prev.weight"];
    let token = 0,
      s = "";
    for (let k = 0; k < pos.length; k++) {
      const x = z.concat(pos[k], prev[token]);
      const h = layer(x, weights["fc.weight"], weights["fc.bias"], relu);
      token = arg(layer(h, weights["out.weight"], weights["out.bias"]));
      if (!token) {
        codeCache.set(i, s);
        return s;
      }
      s += d.tokens[token];
    }
    fail("No valid end token was found.");
  }
  const pipe = new Set(
    "even-list odd-list positive negative squares double absolute unique-elements sort descending cumsum reverse compact tail merge-sort quick-sort bubble-sort insertion-sort selection-sort".split(
      " ",
    ),
  );
  const scalar = new Set(
    "average sum-list max min length median frequencies head last sum-squares all-equal all-unique has-duplicates gcd lcm min-element-index max-element-index most-frequent".split(
      " ",
    ),
  );
  function code(prompt, key) {
    if (
      !key &&
      /\b(?:javascript|typescript|java|rust|php|ruby|bash|sql|website|server|pandas|flask|django|react|game|app|api|in go|c\+\+|c#)(?:\b|$)/i.test(
        prompt,
      )
    )
      fail(
        "This model writes small Python functions. Try a task in the library.",
      );
    if (
      !key &&
      /\b(?:without|except|nonrecursive|non-recursive|instead|calculator)\b/i.test(
        prompt,
      )
    )
      fail(
        "The lesson model cannot guarantee these constraints. Try a listed function.",
      );
    // "values" is otherwise removed as a generic stop word. Preserve dictionary roles.
    if (/\b(?:dict|dictionary)\b/i.test(prompt))
      prompt = prompt
        .replace(/\b(?:ordering|arrange|sorting)\b/gi, "sort")
        .replace(/\bby (?:its |their |the )?values?\b/gi, "by value");
    prompt = prompt
      .replace(/,\s*(?=ignor(?:e|ing)\b)/gi, " ")
      .replace(/\bfilter out\b/gi, "remove");
    // The ordering rule turns nested phrases into a pipeline. Task choice is learned.
    prompt = prompt.replace(
      /^(?:.*?\b(?:to|that)\s+)?(?:compute |return |find |get |calculate )?(?:the )?(sum(?: of (?:the )?squares)?|average|mean|median|maximum|minimum|count|sum of squares|sum the squares) of (?:the )?((?:even|odd|positive|negative|unique|distinct)(?:\s+(?:values|elements|numbers|items))?)(?: in .*)?$/i,
      (_, agg, filter) => "keep " + filter + " then " + agg,
    );
    const parts = key
      ? [""]
      : prompt
          .replace(/\band then\b/gi, "then")
          .split(
            /\s*(?:,?\s*\bthen\b|;|,|->|→|\band\s+(?=(?:sort|square|double|filter|keep|sum|add|remove|reverse|return|count|calculate|take)\b))\s*/i,
          )
          .filter(Boolean);
    if (!parts.length || parts.length > 5)
      fail("Choose one function or up to five pipeline steps.");
    const plans = parts.map((s, step) => {
      const r = key
        ? { i: d.lessons.findIndex((r) => r.key === key), p: 1 }
        : route(s, "code");
      if (
        !key &&
        (!r.known.length ||
          !r.words.some((v) => maps.code.has(v)) ||
          r.p < 0.5 ||
          r.known.length / Math.max(1, r.words.length) < 0.32)
      )
        fail(
          "Unrecognized step “" +
            s +
            "”. Choose a listed function or rephrase it.",
        );
      const lesson = d.lessons[r.i];
      if (!lesson) fail("Missing lesson.");
      if (
        parts.length > 1 &&
        !pipe.has(lesson.key) &&
        !(step === parts.length - 1 && scalar.has(lesson.key))
      )
        fail(
          "Cannot connect " +
            lesson.title +
            " here. Use list transformations followed by one optional summary.",
        );
      return {
        lesson,
        score: key ? null : r.p,
        neighbors: d.links[r.i].map((v) => d.lessons[v].title),
        code: decode(r.i),
      };
    });
    const defs = Array.from(new Set(plans.map((p) => p.code))).join("\n");
    let source = defs,
      example = plans[0].lesson.name + "(" + plans[0].lesson.example + ")";
    if (plans.length > 1) {
      source += "\ndef transform(values):\n    result = list(values)\n";
      for (const p of plans)
        source += "    result = " + p.lesson.name + "(result)\n";
      source += "    return result\n";
      example = "transform([4, 2, 3, 4, -1, 6])";
    }
    return { type: "code", source, example, plans };
  }
  return {
    route,
    column,
    integer,
    decode,
    code,
    lessons: d.lessons,
    math: (q) => solveMath(q, integer, route),
  };
}
if (typeof module !== "undefined") module.exports = createLab;

// Rational arithmetic and an affine expression parser. All arithmetic on
// the primary +, - and * path goes through the digit network. Rational
// reduction, exact division, equation rearrangement and checking are symbolic.
function solveMath(question, integer, route) {
  const err = (s) => {
    throw new Error(s);
  };
  const log = { count: 0, trace: [] },
    steps = [];
  let prompt = question
    .trim()
    .replace(/[×·]/g, "*")
    .replace(/÷/g, "/")
    .replace(/[−–]/g, "-")
    .replace(/\*\*/g, "^")
    .replace(/(\d)\s+[xX]\s+(?=\d)/g, "$1 * ")
    .replace(/\?+$/, "")
    .trim();
  if (prompt.length > 400) err("Please shorten the problem to 400 characters.");
  let expr = prompt
    .replace(
      /^(?:what is|solve(?: for x)?|evaluate|calculate|simplify|compute|find x)\s*:?\s*/i,
      "",
    )
    .replace(/=\s*\??$/, "")
    .trim()
    .replace(/\bX\b/g, "x");
  const abs = (x) => (x < 0n ? -x : x);
  function rational(n, d = 1n) {
    if (!d) err("Division by zero is undefined.");
    if (d < 0n) {
      n = -n;
      d = -d;
    }
    if (String(abs(n)).length > 100 || String(d).length > 100)
      err("Intermediate value too large for this demo.");
    let a = abs(n),
      b = d;
    while (b) {
      [a, b] = [b, a % b];
    }
    return { n: n / a, d: d / a };
  }
  function read(s) {
    if (s.length > 50) err("Use at most 50 characters per number.");
    const [left, right = ""] = s.split(".");
    return rational(BigInt(left + right), 10n ** BigInt(right.length));
  }
  function fmt(a) {
    return String(a.n) + (a.d === 1n ? "" : "/" + a.d);
  }
  function addInt(a, b) {
    const same = a < 0n === b < 0n;
    return (a < 0n ? -1n : 1n) * integer(same ? 0 : 1, abs(a), abs(b), log);
  }
  function product(a, b) {
    if (!a || !b) return 0n;
    return (a < 0n === b < 0n ? 1n : -1n) * integer(2, abs(a), abs(b), log);
  }
  const neg = (a) => rational(-a.n, a.d);
  function add(a, b) {
    return a.d === b.d
      ? rational(addInt(a.n, b.n), a.d)
      : rational(
          addInt(product(a.n, b.d), product(b.n, a.d)),
          product(a.d, b.d),
        );
  }
  const mul = (a, b) =>
    rational(
      product(a.n, b.n),
      a.d === 1n ? b.d : b.d === 1n ? a.d : product(a.d, b.d),
    );
  const div = (a, b) => rational(a.n * b.d, a.d * b.n);
  const zero = rational(0n),
    one = rational(1n);
  const num = (b) => ({ a: zero, b });
  function show(v) {
    if (!v.a.n) return fmt(v.b);
    return (
      (v.a.n === v.a.d ? "" : v.a.n === -v.a.d ? "-" : fmt(v.a) + "·") +
      "x" +
      (v.b.n
        ? (v.b.n > 0n ? " + " : " - ") + fmt(rational(abs(v.b.n), v.b.d))
        : "")
    );
  }
  function calc(l, op, r) {
    const symbolic = l.a.n !== 0n || r.a.n !== 0n;
    let v;
    if (op === "+" || op === "-") {
      const fn = op === "+" ? (x) => x : neg;
      v = { a: symbolic ? add(l.a, fn(r.a)) : zero, b: add(l.b, fn(r.b)) };
    } else if (op === "*") {
      if (l.a.n && r.a.n) err("This solver supports linear equations only.");
      v = {
        a: l.a.n ? mul(l.a, r.b) : r.a.n ? mul(r.a, l.b) : zero,
        b: mul(l.b, r.b),
      };
    } else if (op === "/") {
      if (r.a.n) err("A variable in a divisor is outside the linear solver.");
      v = { a: div(l.a, r.b), b: div(l.b, r.b) };
    } else {
      if (symbolic || r.b.d !== 1n || abs(r.b.n) > 20n)
        err("Use a numeric integer exponent from -20 to 20.");
      if (!l.b.n && !r.b.n)
        err("Zero to the power zero is left undefined here.");
      let p = one;
      for (let i = 0n; i < abs(r.b.n); i++) p = mul(p, l.b);
      v = num(r.b.n < 0n ? div(one, p) : p);
    }
    const display = (t) =>
      t.a.n || t.b.n < 0n || t.b.d !== 1n ? "(" + show(t) + ")" : show(t);
    const opName = { "*": "×", "/": "÷", "-": "−" }[op] || op;
    steps.push(display(l) + " " + opName + " " + display(r) + " = " + show(v));
    return v;
  }
  let story = null;
  if (/[a-wyz]/i.test(expr) || expr.includes("%")) {
    const cleaned = prompt
      .replace(/\$(?=\d)/g, "")
      .replace(/,(?=\d{3}\b)/g, "");
    const numbers = cleaned.match(/\d+(?:\.\d+)?/g) || [];
    if (
      numbers.length !== 2 ||
      /-\s*\d|[+*/^=]|\b(?:not|except|without)\b/i.test(cleaned)
    )
      err(
        "Try a two-number word problem with positive quantities, or type the equation directly.",
      );
    const r = route(cleaned, "math"),
      a = numbers[0],
      b = numbers[1];
    const plans = {
      add: a + "+" + b,
      sub: a + "-" + b,
      revsub: b + "-" + a,
      mul: a + "*" + b,
      div: a + "/" + b,
      pct: a + "*" + b + "/100",
      discount: a + "*(100-" + b + ")/100",
      off: b + "*(100-" + a + ")/100",
      raise: a + "*(100+" + b + ")/100",
      addon: b + "*(100+" + a + ")/100",
      revRatio: b + "*100/" + a,
      ratio: a + "*100/" + b,
      perimeter: "2*(" + a + "+" + b + ")",
      mean: "(" + a + "+" + b + ")/2",
    };
    const hints = {
      add: "Combine quantities",
      sub: "Find the remainder",
      revsub: "Subtract the first from the second",
      mul: "Multiply quantities",
      div: "Divide into equal parts",
      pct: "Find a percentage",
      discount: "Apply a discount",
      off: "Subtract a percentage",
      raise: "Apply an increase",
      addon: "Add a percentage",
      revRatio: "Express the second amount as a percentage of the first",
      ratio: "Express as a percentage",
      perimeter: "Rectangle perimeter",
      mean: "Arithmetic mean",
    };
    const useful = r.known.filter(
      (w) =>
        ![
          "the",
          "a",
          "it",
          "an",
          "my",
          "i",
          "and",
          "on",
          "in",
          "is",
          "are",
          "what",
          "does",
          "how",
          "many",
          "much",
          "if",
          "there",
          "for",
          "of",
          "was",
          "please",
          "can",
          "with",
          "calculate",
          "solve",
          "help",
          "me",
          "answer",
          "at",
          "to",
          "#",
        ].includes(w),
    );
    // Disambiguate which amount is the base, conditional on the selected family.
    const marked = cleaned.toLowerCase().replace(/\d+(?:\.\d+)?/g, "#");
    let resolved = false;
    function choose(k) {
      r.key = k;
      resolved = true;
    }
    if (["sub", "revsub"].includes(r.key)) {
      if (
        /#.*\b(?:sold|sells?|ate|donated|used|spent|lost|gave away|removed|paid)\s+#/.test(
          marked,
        )
      )
        choose("sub");
      else if (
        /\b(?:sold|ate|donated|used|spent|lost|gave away|removed|paid)\s+#\s+(?:out of|of|from)\b.*#/.test(
          marked,
        )
      )
        choose("revsub");
    }
    if (
      ["ratio", "revRatio"].includes(r.key) &&
      /\bpercent(?:age)?\b/.test(marked)
    ) {
      if (/#.*\b(?:saved|save|used|sold|scored)\s+#/.test(marked))
        choose("revRatio");
      else if (/\b(?:saved|save|used|sold|scored)\s+#.*#/.test(marked))
        choose("ratio");
    }
    if (/\b(?:what|which) (?:colou?r|name|time|day)\b/i.test(cleaned))
      err("The numbers cannot answer this question. Try an arithmetic goal.");
    if (
      r.key === "reject" ||
      !useful.filter((x) => !x.startsWith("pct")).length ||
      (!resolved && r.p < 0.71)
    )
      err(
        "Which operation do you mean? Give the goal as well as the two numbers, or enter an expression.",
      );
    if ((r.key === "discount" && +b > 100) || (r.key === "off" && +a > 100))
      err(
        "No confident two-number plan. Try writing the arithmetic expression.",
      );
    story = {
      label: hints[r.key],
      key: r.key,
      score: resolved ? null : r.p,
      resolved,
    };
    expr = plans[r.key];
  }
  if (!expr || /[^0-9.xX+\-*/^()=\s]/.test(expr))
    err("Use numbers, x, parentheses and + − × ÷ ^.");
  let list = expr.toLowerCase().match(/\d+(?:\.\d*)?|\.\d+|\S/g) || [];
  if (list.length > 120 || list.includes("."))
    err("Check expression length and decimal points.");
  let k = 0;
  function atom() {
    let t = list[k++];
    if (t === "(") {
      let v = sum();
      if (list[k++] !== ")") err("Missing closing parenthesis.");
      return v;
    }
    if (t === "x") return { a: one, b: zero };
    if (!t || !/^(\d|\.)/.test(t)) err("Expected a number or a parenthesis.");
    return num(read(t));
  }
  function unary() {
    if (list[k] === "+" || list[k] === "-") {
      const sign = list[k++],
        v = unary();
      return sign === "+" ? v : { a: neg(v.a), b: neg(v.b) };
    }
    const v = atom();
    if (list[k] === "^") {
      k++;
      return calc(v, "^", unary());
    }
    return v;
  }
  function term() {
    let v = unary();
    while (["*", "/", "x", "("].includes(list[k])) {
      const op = list[k] === "x" || list[k] === "(" ? "*" : list[k++];
      v = calc(v, op, unary());
    }
    return v;
  }
  function sum() {
    let v = term();
    while (list[k] === "+" || list[k] === "-") {
      let op = list[k++];
      v = calc(v, op, term());
    }
    return v;
  }
  let l = sum(),
    answer,
    exact = null,
    solved = false;
  if (list[k] === "=") {
    solved = true;
    k++;
    const r = sum(),
      coef = add(l.a, neg(r.a)),
      rhs = add(r.b, neg(l.b));
    steps.push(fmt(coef) + "·x = " + fmt(rhs));
    if (!coef.n) answer = rhs.n ? "No solution" : "All real numbers";
    else {
      exact = div(rhs, coef);
      answer = "x = " + fmt(exact);
      const substitute = (v) =>
        rational(
          v.a.n * exact.n * v.b.d + v.b.n * v.a.d * exact.d,
          v.a.d * exact.d * v.b.d,
        );
      if (fmt(substitute(l)) !== fmt(substitute(r)))
        err("Substitution failed.");
      steps.push("Substitution gives " + fmt(substitute(l)) + " on both sides");
    }
  } else {
    answer = show(l);
    if (!l.a.n) exact = l.b;
  }
  if (k !== list.length) err("Unexpected symbol. Check the expression.");
  const percent = ["ratio", "revRatio"].includes(story?.key);
  if (percent) answer += "%";
  const decimal =
    exact && exact.d !== 1n
      ? String(Number((Number(exact.n) / Number(exact.d)).toPrecision(10))) +
        (percent ? "%" : "")
      : null;
  return { type: "math", answer, steps, expr, story, decimal, solved, log };
}
