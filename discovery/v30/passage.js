// The two GRUs share the existing writer's inference kernels. Each points to
// start and end tokens in one user-provided sentence. Index 0 means no answer.
function passageReader(spec, weights, gru, linear) {
  const index = new Map(spec.vocab.map((s, i) => [s, i]));
  for (const [key, [scale, raw]] of Object.entries(spec.weights)) {
    const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
    weights["passage." + key] = Float32Array.from(
      new Int8Array(bytes.buffer),
      (x) => x * scale,
    );
  }
  const skip = new Set(spec.skip.split(" ")),
    wh = spec.wh.split(" "),
    connectors = spec.connectors.split(" ");
  const normalize = (t) => t.toLowerCase().replaceAll("’", "'");
  const stem = (w) =>
    w.length < 4 ? w : w.replace(/(.{3,}?)(?:ies|ing|ed|es|s)$/, "$1");
  const terms = (a) =>
    new Set(a.filter((v) => !skip.has(v) && /[a-z0-9]/.test(v)).map(stem));
  const embed = (id) =>
    weights["passage.emb.weight"].subarray(id * 16, id * 16 + 16);
  const word = (s) => embed(index.get(s) ?? 1);
  const words = (s) => Array.from(s.matchAll(new RegExp(spec.word, "gu")));
  function question(s) {
    const q = words(s).map((m) => normalize(m[0])),
      set = new Set(q);
    const kind = q.find((w) => wh.includes(w));
    const any = (t) => t.split(" ").some((x) => set.has(x));
    const features = [
      ...wh.map((t) => kind === t),
      any("number many much long far percent amount size old"),
      any("year date century month time day decade years"),
      any("city country state town region place area"),
      set.has("name"),
      set.has("by"),
    ];
    const prompt = new Float64Array(16);
    for (const v of q.slice(0, 24)) word(v).forEach((x, i) => (prompt[i] += x));
    return {
      set,
      keywords: terms(q),
      features,
      kind,
      prompt: prompt.map(
        (x) => x / Math.sqrt(Math.max(1, Math.min(q.length, 24))),
      ),
    };
  }
  function sequence(Q, s) {
    const tok = words(s);
    if (!tok.length || tok.length > spec.maxWords) return null;
    const norm = tok.map((m) => normalize(m[0]));
    const overlap = [...terms(norm)].filter((t) => Q.keywords.has(t));
    const coverage = overlap.length / Math.max(Q.keywords.size, 1);
    const matches = norm.map((t) => Q.keywords.has(stem(t)));
    const x = new Float64Array(80);
    x.set(embed(2), 48);
    x.set(Q.prompt, 64);
    const arr = [x.slice()];
    for (let i = 0; i < tok.length; i++) {
      const raw = tok[i][0],
        v = norm[i],
        prev = norm[i - 1];
      const row = [
        ...Q.features,
        coverage,
        Q.set.has(v),
        matches[i],
        skip.has(v),
        /^\p{Lu}/u.test(raw),
        raw.length > 1 &&
          raw === raw.toUpperCase() &&
          raw !== raw.toLowerCase(),
        /^[0-9]/.test(raw),
        /[0-9]/.test(raw),
        /^[12]\d{3}$/.test(v),
        [",", ":", ";", "-", "—"].includes(v),
        ["(", ")", '"', "“", "”"].includes(v),
        !/^[\p{L}\p{N}]/u.test(raw),
        i === 0,
        i === tok.length - 1,
        Math.min(16, v.length) / 16,
        matches.slice(Math.max(0, i - 5), i).filter(Boolean).length / 5,
        matches.slice(i + 1, i + 6).filter(Boolean).length / 5,
        v.endsWith("ed"),
        v.endsWith("ing"),
        v.endsWith("ly"),
        ...connectors.map((t) => t === prev),
      ];
      x.set(row);
      x.set(word(v), 48);
      arr.push(x.slice());
    }
    return { arr, tok, coverage, overlap };
  }
  function predict(Q, s) {
    const seq = sequence(Q, s);
    if (!seq) return null;
    const { arr, tok, coverage } = seq;
    let h = new Float64Array(spec.width);
    const left = arr.map((x) => (h = gru("passage.left", x, h)));
    h = new Float64Array(spec.width);
    const start = [],
      end = [],
      pair = new Float64Array(2 * spec.width);
    for (let i = arr.length - 1; i >= 0; i--) {
      h = gru("passage.right", arr[i], h);
      pair.set(left[i]);
      pair.set(h, spec.width);
      const r = linear(
        linear(pair, "passage.mix").map(Math.tanh),
        "passage.emit",
      );
      start[i] = r[0];
      end[i] = r[1];
    }
    let lo = 1,
      hi = 1,
      peak = -Infinity;
    for (let i = 1; i < arr.length; i++) {
      for (let j = i; j < Math.min(arr.length, i + 12); j++) {
        const score = start[i] + end[j];
        if (score > peak) {
          lo = i;
          hi = j;
          peak = score;
        }
      }
    }
    const last = tok[hi - 1];
    const span = s.slice(tok[lo - 1].index, last.index + last[0].length);
    const mass = (scores, at) =>
      1 / scores.reduce((z, y) => z + Math.exp(y - scores[at]), 0);
    return {
      sentence: s,
      span,
      coverage,
      overlap: seq.overlap,
      margin: (peak - start[0] - end[0]) / 2,
      confidence: Math.sqrt(mass(start, lo) * mass(end, hi)),
      start,
      end,
    };
  }
  function search(q, lines) {
    const Q = question(q);
    if (!Q.kind || !Q.keywords.size) return null;
    // Prune before recurrent scoring. Only original text can be returned.
    const ranked = [];
    for (const sentence of lines) {
      const ts = words(sentence);
      if (ts.length < 2 || ts.length > spec.maxWords) continue;
      const tags = terms(ts.map((t) => normalize(t[0])));
      const hits = [...Q.keywords].filter((v) => tags.has(v)).length;
      if (hits) ranked.push({ sentence, hits });
    }
    ranked.sort((a, b) => b.hits - a.hits);
    let best = null;
    for (const { sentence } of ranked.slice(0, 5)) {
      const p = predict(Q, sentence);
      if (
        !p ||
        !/[\p{L}\d]/u.test(p.span) ||
        Q.set.has(normalize(p.span)) ||
        normalize(q).includes(normalize(p.span))
      )
        continue;
      const score =
        p.margin +
        2 * p.coverage +
        Math.log(Math.max(p.confidence, 1e-6)) * 0.65;
      if (!best || score > best.score) best = { ...p, score };
    }
    return best;
  }
  // Lexical guard shared by the old short-sentence reader and the new
  // one. A name hit alone is weak evidence for an unseen predicate.
  function supported(q, sentence) {
    const tags = terms(words(sentence).map((t) => normalize(t[0])));
    const names = terms(
      words(sentence)
        .filter((t) => /^\p{Lu}/u.test(t[0]))
        .map((t) => normalize(t[0])),
    );
    const content = words(q)
      .map((t) => t[0])
      .filter((t) => /^[a-z]/.test(t) && !skip.has(normalize(t)));
    const keys = content
      .map((t) => stem(normalize(t)))
      .filter(
        (t) =>
          !names.has(t) &&
          ![
            "year",
            "city",
            "country",
            "date",
            "time",
            "person",
            "place",
            "number",
          ].includes(t),
      );
    if (!keys.length) return true;
    return keys.some(
      (k) =>
        tags.has(k) ||
        [...tags].some(
          (v) =>
            v.length > 3 && k.length > 3 && v.slice(0, 4) === k.slice(0, 4),
        ),
    );
  }
  function extract(q, lines, threshold = 4.5) {
    const p = search(q, lines);
    return p &&
      p.score >= threshold &&
      p.coverage >= 0.45 &&
      p.confidence >= 0.4 &&
      supported(q, p.sentence)
      ? p
      : null;
  }
  return { question, predict, search, supported, extract };
}
if (typeof module !== "undefined") module.exports = passageReader;
