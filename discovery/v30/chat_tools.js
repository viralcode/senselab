// Bounded offline tools. User input is data, never JavaScript or Python.
function chatCalculation(message, last) {
  if (message.length > 250) return null;
  let s = message
    .toLowerCase()
    .trim()
    .replace(/[?!=.]+$/, "")
    .replace(
      /^(?:please +)?(?:(?:can|could|would) you +)?(?:tell me +)?(?:what(?:'s| is)|how much is|calculate|evaluate|solve|compute|work out) +/,
      "",
    )
    .replace(/^(?:and |now |then )+/, "")
    .replace(/[×]/g, "*")
    .replace(/÷/g, "/")
    .replace(/−/g, "-")
    .replace(/(\d)\s*x\s*(?=\d)/g, "$1*")
    .replace(/\b(?:plus|added to)\b/g, "+")
    .replace(/\bminus\b/g, "-")
    .replace(/\b(?:times|multiplied by)\b/g, "*")
    .replace(/\bdivided by\b/g, "/")
    .replace(/\b(?:to the power of)\b/g, "^")
    .replace(/\s*(?:percent|%)\s*of\s*/g, "/100*")
    .replace(/^multiply (.+?) by (.+)$/, "($1)*($2)")
    .replace(/^divide (.+?) by (.+)$/, "($1)/($2)")
    .replace(/^add (.+?) (?:and|to) (.+)$/, "($1)+($2)")
    .replace(/^subtract (.+?) from (.+)$/, "($2)-($1)")
    .replace(/^double (.+)$/, "2*($1)")
    .replace(/^triple (.+)$/, "3*($1)")
    .replace(/^(?:(?:the )?square root of |sqrt)(.+)$/, "($1)^0.5")
    .replace(/^square (?:of )?(.+)$/, "($1)^2")
    .replace(/^(.+) squared$/, "($1)^2")
    .replace(/\*\*/g, "^");
  const prev = last != null && Number.isFinite(last);
  if (prev) {
    s = s.replace(
      /\b(?:(?:the |your )?(?:last |previous )?(?:result|answer)|that|it)\b/g,
      "ans",
    );
    if (/^[+*/^]/.test(s)) s = "ans" + s;
    s = s
      .replace(/^add ([\d.]+)$/, "ans+$1")
      .replace(/^subtract ([\d.]+)$/, "ans-$1")
      .replace(/^multiply by ([\d.]+)$/, "ans*$1")
      .replace(/^divide by ([\d.]+)$/, "ans/$1");
  }
  s = s.trim();
  if (
    !s ||
    !/[+*/^-]/.test(s) ||
    /[^\d.()+*/^\s-]/.test(s.replace(/\bans\b/g, "")) ||
    (!prev && s.includes("ans"))
  )
    return null;
  const tokens = s.match(/\d+(?:\.\d*)?|\.\d+|ans|\S/g) || [];
  if (tokens.length > 80) return null;
  let index = 0;
  const steps = [];
  const fmt = (n) => Number(n.toPrecision(12)).toString();
  const precedence = { "+": 1, "-": 1, "*": 2, "/": 2, "^": 3 };
  function expression(level = 0) {
    const t = tokens[index++];
    let value;
    if (t === "(") {
      value = expression();
      if (tokens[index++] !== ")") throw Error();
    } else if (t === "+" || t === "-")
      value = (t === "-" ? -1 : 1) * expression(3);
    else if (t === "ans") value = last;
    else if (t && /^[\d.]/.test(t)) value = Number(t);
    else throw Error();
    if (!Number.isFinite(value)) throw Error();
    while ((precedence[tokens[index]] || 0) >= Math.max(1, level)) {
      const op = tokens[index++],
        b = expression(precedence[op] + (op === "^" ? 0 : 1)),
        a = value;
      if (op === "/" && b === 0)
        throw RangeError("Division by zero is undefined.");
      value =
        op === "+"
          ? a + b
          : op === "-"
            ? a - b
            : op === "*"
              ? a * b
              : op === "/"
                ? a / b
                : a ** b;
      if (!Number.isFinite(value) || Math.abs(value) > Number.MAX_SAFE_INTEGER)
        throw RangeError("That result is outside my calculator's range.");
      steps.push(fmt(a) + " " + op + " " + fmt(b) + " = " + fmt(value));
    }
    return value;
  }
  try {
    const value = expression();
    if (index !== tokens.length || !steps.length) return null;
    return { text: fmt(value), value, detail: steps.join("\n") };
  } catch (e) {
    return e instanceof RangeError ? { text: e.message } : null;
  }
}

// A question and a sentence form the input to a bidirectional span reader.
// No name, place or answer vocabulary is required. Preserve offsets for copying.
function chatReaderInput(q, line) {
  const tokens = Array.from(
    line.matchAll(/[\p{L}\p{N}]+(?:['’:-][\p{L}\p{N}]+)*/gu),
  );
  const type = q.match(/\b(who|where|when|what|which)\b/i)?.[1].toLowerCase();
  const question = new Set(q.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []);
  const features = tokens.map(([t], i) => {
    const w = t.toLowerCase();
    return [
      type === "who",
      type === "where",
      type === "when",
      type === "what" || type === "which",
      question.has(w),
      /^\p{Lu}/u.test(t),
      /^\d/.test(w),
      /^(?:in|at|near|from|to|inside|outside|by)$/.test(w),
      /^(?:on|during|before|after|until|since|last|next|every)$/.test(w),
      /^(?:is|are|was|were|means|named|called)$/.test(w),
      /^(?:a|an|the|our|my|their|your)$/.test(w),
      /^(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|morning|evening|noon|midnight|tomorrow|today|yesterday|january|february|march|april|may|june|july|august|september|october|november|december|am|pm)$/.test(
        w,
      ),
      i === 0,
      i === tokens.length - 1,
      /^(?:will|can|has|have|had)$/.test(w),
      /^(?:and|but|or|so)$/.test(w),
    ].map(Number);
  });
  return { tokens, features, type };
}

// Keep a small index of the user's own text in memory for this conversation.
// Rank sentences by query coverage and specificity. Always quote the source.
function chatReading() {
  const stop = new Set(
    "what was is who when how with does do did tell me i we you about which to a an it on that this they he she and the of for are were has have could would from by in my your where can please why there as s at will more explain happened remember notes note text according called said".split(
      " ",
    ),
  );
  const words = (s) => [
    ...new Set(
      (
        s
          .toLowerCase()
          .normalize("NFKC")
          .match(/[\p{L}\p{N}]+/gu) || []
      )
        .filter((w) => !stop.has(w))
        .map((w) =>
          w
            .replace(/^built$/, "build")
            .replace(/(ch|sh|x|z)es$/, "$1")
            .replace(/([^aeiou])ies$/, "$1y")
            .replace(/([^s])s$/, "$1")
            .replace(/(.{3})ed$/, "$1"),
        ),
    ),
  ];
  let rows = [],
    recent = [],
    focus = null;
  function add(s) {
    const lines = s
      .trim()
      .split(/(?<=[.!?])\s+|\n+/u)
      .map((t) => t.trim())
      .filter(Boolean);
    if (!lines.length || lines.length > 180 || s.length > 12000)
      throw Error(
        "Use a shorter passage, up to 12,000 characters and 180 sentences.",
      );
    recent = lines.map((line) => ({ line, tags: words(line) }));
    for (const line of recent) {
      const key = line.line
        .match(/^(.{1,80}?)\s+(?:is|was|are|means)\s+/i)?.[0]
        .toLowerCase();
      if (key)
        rows = rows.filter((row) => !row.line.toLowerCase().startsWith(key));
      rows.push(line);
    }
    rows = rows.slice(-240);
    focus = null;
    return recent.length;
  }
  function summary() {
    const freq = new Map();
    for (const row of recent)
      for (const w of row.tags) freq.set(w, (freq.get(w) || 0) + 1);
    const scores = recent.map((r, i) => ({
      i,
      score:
        r.tags.reduce((sum, w) => sum + Math.log(freq.get(w)), 0) /
          Math.sqrt(1 + r.tags.length) +
        1 / (i + 1),
    }));
    return scores
      .sort((a, b) => b.score - a.score)
      .slice(0, Math.min(3, Math.ceil(recent.length / 2)))
      .sort((a, b) => a.i - b.i)
      .map((x) => recent[x.i].line)
      .join("\n");
  }
  function read(q, link) {
    if (!rows.length) return null;
    let query = words(q);
    const pronoun =
      link && /\b(?:it|she|he|they|its|their|her|his|this|that)\b/i.test(q);
    if (
      link &&
      focus &&
      /^(?:and )?(?:who|where|when)(?: (?:is|was|did|does) (?:it|that|this)(?: happen)?)?$/i.test(
        q,
      )
    )
      return focus.line;
    if (pronoun && focus)
      query = [...new Set([...query, ...focus.tags.slice(0, 1)])];
    if (!query.length) return null;
    const matches = new Map();
    for (const w of query)
      matches.set(w, rows.filter((row) => row.tags.includes(w)).length);
    const weight = (w) =>
      1 + Math.log((rows.length + 1) / (1 + matches.get(w)));
    const total = query.reduce((s, w) => s + weight(w), 0);
    let best = null,
      score = 0;
    for (const row of rows) {
      const overlap = query.filter((w) => row.tags.includes(w));
      const fit = overlap.reduce((s, w) => s + weight(w), 0) / total;
      if (fit < 0.46 || !overlap.length) continue;
      let rank = fit / (1 + row.tags.length / 100);
      if (
        /\b(?:when|time|date)\b/i.test(q) &&
        /\b(?:\d+|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b/i.test(
          row.line,
        )
      )
        rank += 0.1;
      if (rank >= score) {
        score = rank;
        best = row;
      }
    }
    if (!best) return null;
    focus = best;
    return best.line;
  }
  return {
    add,
    read,
    lines: () => rows.map((r) => r.line),
    focusLine(line) {
      focus = rows.find((r) => r.line === line) || focus;
    },
    summary,
    get count() {
      return rows.length;
    },
  };
}

// Small offline reference for the capital question and its elliptical follow-ups.
function chatAtlas() {
  const countries = new Map();
  const entries = [
    "Argentina|Buenos Aires",
    "Australia|Canberra",
    "Austria|Vienna",
    "Bangladesh|Dhaka",
    "Belgium|Brussels",
    "Brazil|Brasília",
    "Canada|Ottawa",
    "Chile|Santiago",
    "China|Beijing",
    "Colombia|Bogotá",
    "Cuba|Havana",
    "Denmark|Copenhagen",
    "Egypt|Cairo",
    "Finland|Helsinki",
    "France|Paris",
    "Germany|Berlin",
    "Greece|Athens",
    "Hungary|Budapest",
    "Iceland|Reykjavík",
    "India|New Delhi",
    "Ireland|Dublin",
    "Italy|Rome",
    "Japan|Tokyo",
    "Kenya|Nairobi",
    "Mexico|Mexico City",
    "Nepal|Kathmandu",
    "New Zealand|Wellington",
    "Nigeria|Abuja",
    "Norway|Oslo",
    "Pakistan|Islamabad",
    "Peru|Lima",
    "Poland|Warsaw",
    "Portugal|Lisbon",
    "Russia|Moscow",
    "Saudi Arabia|Riyadh",
    "Singapore|Singapore",
    "South Korea|Seoul",
    "Spain|Madrid",
    "Sweden|Stockholm",
    "Thailand|Bangkok",
    "Turkey|Ankara",
    "Ukraine|Kyiv",
    "the United Arab Emirates|Abu Dhabi|UAE",
    "the United Kingdom|London|UK|Britain",
    "the United States|Washington, D.C.|USA|US|United States of America",
    "Vietnam|Hanoi",
  ];
  for (const item of entries) {
    const [subject, fact, ...aliases] = item.split("|");
    for (const label of [subject.replace(/^the /, ""), ...aliases])
      countries.set(label.toLowerCase(), { subject, fact });
  }
  return function (q, follow) {
    const m = q.match(
      /^(?:(?:can you )?(?:tell me |name |give me )?(?:what(?:'s| is) )?(?:the )?capital(?: city)? of |(?:what(?:'s| is) )?)(?:the )?(.+?)(?:'s capital(?: city)?)?$/i,
    );
    if (!m || (!follow && !/\bcapital\b/i.test(q))) return null;
    return countries.get(m[1].toLowerCase());
  };
}
if (typeof module !== "undefined")
  module.exports = { chatAtlas, chatReading, chatCalculation, chatReaderInput };
