// The browser, CLI, and benchmark share this decoder. No task IDs or program texts.
function experienceWriter(meta) {
  const weights = {};
  for (const [name, encoded] of Object.entries(meta.arrays)) {
    const bytes = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    weights[name] =
      name in meta.scales
        ? Float32Array.from(
            new Int8Array(bytes.buffer),
            (v) => v * meta.scales[name],
          )
        : new Float32Array(bytes.buffer);
  }
  const w = weights,
    stops = new Set(meta.stop);
  const dictionary = new Map(meta.words.map((word, i) => [word, i + 1]));
  const tokens = new Map(meta.tokens.map((t, i) => [t, i]));
  function features(q) {
    const norm = q.toLowerCase().replace(/\b([123])\s*-?\s*d\b/g, "$1d");
    const words = (norm.match(/[0-9]+d?|[a-z]+/g) || [])
      .filter((s) => !stops.has(s))
      .map((t) => (Object.hasOwn(meta.normal, t) ? meta.normal[t] : t));
    const grams = words.concat(
      words.slice(1).map((s, i) => words[i] + " " + s),
    );
    for (let word of words)
      if (word.length > 4)
        for (let j = 0; j + 4 <= word.length; j++)
          grams.push("~" + word.slice(j, j + 4));
    return grams.map((g) => dictionary.get(g)).filter(Boolean);
  }
  function linear(x, name, base) {
    const a = w[name + ".weight"],
      b = base || w[name + ".bias"],
      d = x.length;
    const y = new Float64Array(a.length / d);
    for (let j = 0; j < y.length; j++) {
      let s = b ? b[j] : 0,
        k = j * d;
      for (let i = 0; i < d; i += 4)
        s +=
          a[k + i] * x[i] +
          a[k + i + 1] * x[i + 1] +
          a[k + i + 2] * x[i + 2] +
          a[k + i + 3] * x[i + 3];
      y[j] = s;
    }
    return y;
  }
  function softmax(z) {
    const peak = Math.max(...z),
      p = z.map((x) => Math.exp(x - peak)),
      s = p.reduce((a, b) => a + b);
    return p.map((a) => a / s);
  }
  function plan(q) {
    const ids = features(q),
      v = new Float64Array(160);
    if (!ids.length) return null;
    for (const j of ids)
      for (let i = 0; i < v.length; i++) v[i] += w["words.weight"][j * 160 + i];
    if (meta.connected) {
      const gate = linear(v, "route").map((x) => 0.7 / (1 + Math.exp(-x)));
      const msg = Array.from({ length: 4 }, (_, i) =>
        linear(v.subarray(40 * i, 40 * (i + 1)), "peers").map(Math.tanh),
      );
      for (let j = 0; j < 4; j++) {
        const mix = softmax(
          Float64Array.from(
            w.links.slice(j * 4, j * 4 + 4),
            (x, k) => x - (j === k ? 4 : 0),
          ),
        );
        for (let i = 0; i < 40; i++)
          for (let k = 0; k < 4; k++)
            v[j * 40 + i] += gate[j] * mix[k] * msg[k][i];
      }
    }
    const key = Array.from(v, Math.tanh);
    return { key, base: linear(key, "goal") };
  }
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  function unit(x) {
    const n = Math.sqrt(dot(x, x)) || 1;
    return x.map((t) => t / n);
  }
  function initial() {
    return { ids: [], sum: new Float64Array(20), cost: 0 };
  }
  function advance(b, id, cost, total) {
    return { ids: b.ids.concat(id), sum: total, cost: b.cost + cost };
  }
  function step(base, b) {
    const t = b.ids.length,
      span = meta.span;
    const inputs = new Float64Array(span * 20 + 52),
      total = b.sum.slice();
    for (let k = 0; k < span; k++) {
      const id = b.ids[t - span + k] || 0;
      const emb = w["tokens.weight"].subarray(id * 20, id * 20 + 20);
      inputs.set(emb, k * 20);
      if (k === span - 1) for (let i = 0; i < 20; i++) total[i] += emb[i];
    }
    const pos = w["positions.weight"].subarray(32 * t, 32 * t + 32);
    inputs.set(pos, 20 * span);
    inputs.set(
      total.map((x) => x / Math.sqrt(t + 1)),
      20 * span + 32,
    );
    const h = linear(inputs, "context", base).map((x) => Math.max(x, 0));
    return { z: linear(h, "predict"), total, h };
  }
  function top(z, k) {
    const indices = [];
    for (let i = 0; i < z.length; i++) {
      let j = indices.length;
      if (j === k && z[i] <= z[indices[j - 1]]) continue;
      while (j > 0 && z[indices[j - 1]] < z[i]) j--;
      indices.splice(j, 0, i);
      if (indices.length > k) indices.pop();
    }
    return indices;
  }
  // A local, trainable output projection per taught experience.
  // Only alter the routing of local adapters. Never change base-model features.
  const alias = new Map([
    ["letter", "character"],
    ["letters", "character"],
    ["sums", "sum"],
    ["totals", "sum"],
    ["increasing", "ascending"],
    ["decreasing", "descending"],
    ["every", "each"],
    ["all", "each"],
    ["extract", "get"],
  ]);
  const neutral = new Set(["list", "matrix", "each", "element"]);
  function signature(q) {
    const words = (
      q
        .toLowerCase()
        .replace(/\bhow\s+many\b/g, "count")
        .match(/-?\d+(?:\.\d+)?|[a-z]+|[<>!=]=?/g) || []
    )
      .map((w) => alias.get(w) ?? w)
      .filter((w) => !stops.has(w))
      .map((w) => (Object.hasOwn(meta.normal, w) ? meta.normal[w] : w));
    const core = words.filter((w) => !neutral.has(w));
    const key = (core.length ? core : words).join(" ");
    return key.replace(/^(row|column) (sum|mean|count|product)$/, "$2 $1");
  }
  function compatible(q, lesson) {
    if (!lesson.prompt || q === lesson.prompt) return true;
    const a = signature(q),
      b = signature(lesson.prompt);
    if (a === b) return true;
    // Preserve comparison direction, quantities and constraints even when
    // the embedding barely changes or drops an out-of-vocabulary token.
    const anchors = (s) =>
      s
        .split(" ")
        .filter((w) =>
          /^(?:-?\d+(?:\.\d+)?|[<>!=]=?|ascending|descending|first|second|last|even|odd|positive|negative|zero|zeros|nonzero|double|triple|minimum|maximum|longest|shortest|character|word|sentence|column|sum|product|count|mean|distinct|duplicate|not|without|except|exclude|include|only|before|after|above|below|greater|less)$/.test(
            w,
          ),
        )
        .join(" ");
    return anchors(a) === anchors(b);
  }
  function matches(key, mem) {
    const q = unit(key);
    return mem
      .map((m) => [m, dot(q, m.center)])
      .filter(([, s]) => s > 0.62)
      .map(([m, s]) => [m, Math.min(1, (s - 0.62) / 0.25)]);
  }
  function descriptor(h, t) {
    const x = new Float64Array(80);
    const pos = w["positions.weight"].subarray(t * 32, t * 32 + 32);
    x.set(unit(Float64Array.from(pos)), 0);
    for (let i = 0; i < 256; i++)
      x[32 + (i % 48)] += (i % 7 < 3 ? 1 : -1) * h[i];
    x.set(unit(x.slice(32)), 32);
    return x;
  }
  function adapt(z, x, m, strength) {
    const a = m.delta;
    for (let j = 0; j < z.length; j++) {
      let s = 0;
      for (let i = 0; i < x.length; i++) s += a[80 * j + i] * x[i];
      z[j] += s * strength;
    }
  }
  function decode(q, width = 1, mem = []) {
    const p = plan(q);
    if (!p) return [];
    const allowed = mem.filter((m) => compatible(q, m));
    const exact = allowed.filter((m) => m.prompt === q);
    const equivalent = exact.length
      ? exact
      : allowed.filter((m) => m.prompt && signature(q) === signature(m.prompt));
    let active = matches(p.key, allowed);
    if (
      equivalent.length === 1 &&
      dot(unit(p.key), equivalent[0].center) > 0.5
    ) {
      const lesson = equivalent[0];
      p.base = linear(
        lesson.center.map((v) => v * lesson.norm),
        "goal",
      );
      active = [[lesson, 1]];
    } else if (active.length) {
      const order = active
        .map(([m]) => [m, dot(unit(p.key), m.center)])
        .sort((a, b) => b[1] - a[1]);
      const [winner, similarity] = order[0];
      if (similarity > 0.75 && similarity - (order[1]?.[1] || 0) > 0.1) {
        const aligned = winner.center.map(
          (v, i) => 0.94 * winner.norm * v + 0.06 * p.key[i],
        );
        p.base = linear(aligned, "goal");
        active = matches(aligned, allowed);
      }
    }
    let beams = [initial()],
      finished = [];
    for (let t = 0; t < 110 && beams.length; t++) {
      let next = [];
      for (let b of beams) {
        const { z, total, h } = step(p.base, b);
        if (active.length) {
          const x = descriptor(h, t);
          for (const [m, s] of active) adapt(z, x, m, s);
        }
        const probs = softmax(z);
        for (let id of top(probs, width)) {
          const cost = -Math.log(Math.max(1e-30, probs[id]));
          if (!id) {
            if (b.ids.length)
              finished.push({
                code: b.ids.map((i) => meta.tokens[i]).join(""),
                cost: (b.cost + cost) / Math.sqrt(t + 1),
                length: t,
                lessons: active.length,
              });
          } else next.push(advance(b, id, cost, total));
        }
      }
      next.sort((a, b) => a.cost - b.cost);
      beams = next.slice(0, width);
      if (
        finished.length >= width &&
        (!beams.length ||
          beams[0].cost / Math.sqrt(111) >=
            finished.sort((a, b) => a.cost - b.cost)[width - 1].cost)
      )
        break;
    }
    return finished.sort((a, b) => a.cost - b.cost).slice(0, width);
  }
  function teach(q, code, mem = []) {
    const p = plan(q);
    if (!p) throw Error("Include a known English term in your request.");
    const chunks =
      code.match(
        /\n *| ?[a-zA-Z_]\w*| ?\d+| ?(?:==|!=|\*\*|\/\/|>=|<=|\+=|-=|\*=|:=)| ?./g,
      ) || [];
    if (chunks.join("") !== code || chunks.length > 108 || !chunks.length)
      throw Error("Use a short function of 108 tokens or fewer.");
    const ids = chunks.map((s) => {
      if (!tokens.has(s))
        throw Error(
          "Unknown Python token " +
            JSON.stringify(s) +
            ". Try simpler Python or different spacing.",
        );
      return tokens.get(s);
    });
    const m = {
      center: unit(p.key),
      norm: Math.sqrt(dot(p.key, p.key)),
      delta: new Float32Array(80 * meta.tokens.length),
    };
    // Fit against the unchanged base, matching isolated replay of an exact lesson.
    const rows = [];
    let b = initial();
    for (const id of ids.concat(0)) {
      const { z, h, total } = step(p.base, b),
        x = descriptor(h, b.ids.length);
      rows.push({ x, z, id });
      b = advance(b, id, 0, total);
    }
    const losses = [];
    for (let pass = 0; pass < 48; pass++) {
      let wrong = 0,
        loss = 0;
      for (const { x, z, id } of rows) {
        const pred = z.slice();
        adapt(pred, x, m, 1);
        const probs = softmax(pred);
        loss -= Math.log(Math.max(1e-30, probs[id]));
        if (top(pred, 1)[0] !== id) wrong++;
        if (pass === 47) continue;
        for (let j = 0; j < probs.length; j++) {
          const rate = 1.7 * (Number(id === j) - probs[j]);
          if (Math.abs(rate) < 1e-7) continue;
          for (let k = 0; k < x.length; k++) m.delta[j * 80 + k] += rate * x[k];
        }
      }
      losses.push(loss / rows.length);
      if (!wrong && pass >= 6) break;
    }
    if (decode(q, 1, mem.concat({ ...m, prompt: q }))[0]?.code !== code)
      throw Error("Could not learn the entire correction. No changes saved.");
    return { m, losses };
  }
  const ext = meta.instruction;
  const vocabulary = new Map(ext?.words.map((word, i) => [word, i]));
  if (ext)
    for (const [name, [scale, raw]] of Object.entries(ext.weights)) {
      const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
      w["extra." + name] = Float32Array.from(
        new Int8Array(bytes.buffer),
        (v) => v * scale,
      );
    }
  // Site aliases resolve values only. The retrieved signature determines the action.
  const sites = new Map(
    Object.entries({
      google: "www.google.com",
      youtube: "www.youtube.com",
      github: "github.com",
      wikipedia: "www.wikipedia.org",
      reddit: "www.reddit.com",
      bing: "www.bing.com",
      duckduckgo: "duckduckgo.com",
      gmail: "mail.google.com",
      linkedin: "www.linkedin.com",
      facebook: "www.facebook.com",
      instagram: "www.instagram.com",
      openai: "openai.com",
      amazon: "www.amazon.com",
      stackoverflow: "stackoverflow.com",
      netflix: "www.netflix.com",
    }),
  );
  const api = meta.api,
    skip = new Set(api?.skip),
    index = new Map(api?.words.map((t, i) => [t, i]));
  if (api)
    for (const [name, [scale, raw]] of Object.entries(api.weights)) {
      const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
      w["api." + name] = Float32Array.from(
        new Int8Array(bytes.buffer),
        (v) => v * scale,
      );
    }
  function scriptDraft(signature, argument) {
    const [module, method, type] = signature;
    const offset = type === "none" ? 256 : 0;
    const goal = w["api.goal"].subarray(offset, offset + 256);
    let b = initial(),
      code = "";
    const pointers = [module, method, argument];
    for (let t = 0; t < 24; t++) {
      const { h, z, total } = step(goal, b);
      const scores = new Float64Array(z.length + 3);
      scores.set(z);
      const delta = linear(h, "api.repair");
      api.indices.forEach((id, j) => (scores[id] += delta[j]));
      const [id] = top(scores, 1);
      if (!id)
        return {
          code,
          desktop: true,
          api: module + "." + method,
          length: t,
          lessons: 0,
        };
      const piece = id < z.length ? meta.tokens[id] : pointers[id - z.length];
      if (piece == null) return null;
      if (code.endsWith("import") && id === z.length) code += " ";
      code += piece;
      b = advance(b, id < z.length ? id : 0, 0, total);
    }
    return null;
  }
  function retrieve(q) {
    if (!api) return {};
    const urls = [],
      numbers = [];
    const refuse = (reason) => ({ reason });
    const unsure =
      "I can’t reliably match this request to a supported operation. Try one short Python function, a quoted message, or a desktop script such as opening a URL.";
    const address =
      "Give one full HTTP or HTTPS address for the page you want to open.";
    const masked = q.replace(
      /"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|“[^”]*”|‘[^’]*’|(?:[a-z][a-z0-9+.-]*:\/\/|(?:[a-z0-9-]+\.)+[a-z]{2,}\b)[^\s"'“”‘’]*|[a-z]+|\d+(?:\.\d+)?/gi,
      (token) => {
        const quoted = /^["'“‘]/.test(token);
        const raw = quoted
          ? token.slice(1, -1)
          : token.replace(/[.,!?)]+$/, "");
        const alias = sites.get(raw.toLowerCase());
        if (
          alias ||
          /^(?:[a-z][a-z0-9+.-]*:\/\/|(?:[a-z0-9-]+\.)+[a-z]{2,}\b)/i.test(raw)
        ) {
          try {
            if (
              !alias &&
              !raw.includes("://") &&
              !/\.(?:com|edu|org|net|io|co|uk|ai|dev|app|gov|in|de|fr|ca|example|test)(?:[:/?#]|$)/i.test(
                raw,
              )
            ) {
              urls.push(null);
              return " target ";
            }
            const url = new URL(
              alias
                ? "https://" + alias
                : raw.includes("://")
                  ? raw
                  : "https://" + raw,
            );
            urls.push(
              /^https?:$/.test(url.protocol) &&
                !url.username &&
                !url.password &&
                !/[\s\\]/.test(raw)
                ? url.href
                : null,
            );
          } catch {
            urls.push(null);
          }
          return " target ";
        }
        if (quoted) return " message ";
        if (/^\d/.test(raw)) {
          numbers.push(Number(raw));
          return " digit ";
        }
        return raw;
      },
    );
    const terms = (masked.toLowerCase().match(/[a-z]+/g) || []).filter(
      (t) => !skip.has(t),
    );
    const x = new Float64Array(api.words.length);
    for (const t of terms) if (index.has(t)) x[index.get(t)] = 1;
    const p = softmax(linear(x, "api.route")),
      [best] = top(p, 1);
    // Require evidence outside the copied value. Generic wrapper words alone
    // must not make an unknown action look like a message.
    const message = terms.some(
      (t) =>
        index.has(t) && w["api.route.weight"][x.length + index.get(t)] > 1.4,
    );
    if (!urls.length && terms.length > 10) return { message };
    if (
      !message &&
      /\b[a-z][a-z0-9+.-]*:(?!\/\/)/i.test(q) &&
      !urls.length &&
      !/\bsolve\s*\(/.test(q)
    )
      return refuse(unsure);
    const content = terms.filter(
      (t) => !["python", "target", "message", "digit"].includes(t),
    );
    if (!content.some((t) => index.has(t) || dictionary.has(t)) && !message)
      return refuse(unsure);
    if (best === 2 && p[best] > 0.55 && !message) return refuse(unsure);
    if (
      terms.some((t) => t === "not" || t === "never") &&
      (urls.length || best >= 3)
    )
      return refuse(unsure);
    if (best >= 3 && p[best] > 0.55) {
      const entry = api.catalog[best - 3],
        type = entry[2];
      let argument;
      if (type === "url") {
        if (
          urls.length !== 1 ||
          !urls[0] ||
          numbers.length ||
          content.some((t) => !index.has(t))
        )
          return refuse(address);
        argument = JSON.stringify(urls[0]);
      } else if (type === "seconds") {
        if (
          numbers.length !== 1 ||
          numbers[0] > 86400 ||
          /[-+]/.test(q) ||
          urls.length
        )
          return refuse(unsure);
        argument = String(numbers[0]);
      } else if (
        urls.length ||
        numbers.length ||
        content.some((t) => !index.has(t))
      )
        return refuse(unsure);
      return { script: scriptDraft(entry, argument) };
    }
    if (best === 2 && p[best] > 0.55 && !terms.includes("message"))
      return refuse(unsure);
    if (urls.length && !message) return refuse(address);
    if (best >= 3) return refuse(unsure);
    return { message };
  }
  const sem = meta.semantic;
  const lexicon = new Map(sem?.vocab.map((s, i) => [s, i]));
  if (sem)
    for (const [name, [scale, raw]] of Object.entries(sem.weights)) {
      const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
      const key = name
        .replace(".weight_ih", ".ih.weight")
        .replace(".weight_hh", ".hh.weight")
        .replace(".bias_ih", ".ih.bias")
        .replace(".bias_hh", ".hh.bias");
      w[key] = Float32Array.from(new Int8Array(bytes.buffer), (v) => v * scale);
    }
  function gru(name, x, h) {
    const a = linear(x, name + ".cell.ih"),
      b = linear(h, name + ".cell.hh"),
      n = h.length;
    const sigmoid = (v) => 1 / (1 + Math.exp(-v));
    return h.map((v, i) => {
      const r = sigmoid(a[i] + b[i]),
        z = sigmoid(a[i + n] + b[i + n]);
      return z * v + (1 - z) * Math.tanh(a[i + 2 * n] + r * b[i + 2 * n]);
    });
  }
  function meaning(q) {
    if (!sem || /[^a-z\s.,?!]/i.test(q)) return null;
    const terms = q.toLowerCase().match(/[a-z]+/g) || [];
    if (!terms.length || terms.length > 12) return null;
    const ids = terms.map((t) => lexicon.get(t) ?? 1);
    if (ids.every((id) => id === 1)) return null;
    let h = new Float64Array(48);
    const pool = new Float64Array(48);
    for (const id of ids) {
      h = gru(
        "meaning",
        w["meaning.emb.weight"].subarray(id * 32, id * 32 + 32),
        h,
      );
      for (let i = 0; i < h.length; i++) pool[i] += h[i];
    }
    const scores = new Float64Array(sem.routes.length + 1);
    for (let i = 0; i < scores.length; i++) {
      const v = w["meaning.prototypes"].subarray(48 * i, 48 * (i + 1));
      scores[i] =
        (14 * dot(v, pool)) /
        Math.max(1e-9, Math.sqrt(dot(v, v) * dot(pool, pool)));
    }
    const probabilities = softmax(scores),
      [best] = top(scores, 1);
    if (!best) return null;
    return { route: sem.routes[best - 1], confidence: probabilities[best] };
  }
  // Recompute each clause's state after every selection. Direction is learned.
  function order(parts, link) {
    const k = sem?.links.indexOf(link) ?? -1;
    if (k < 0 || parts.length < 2 || parts.length > 24) return null;
    // The order GRU was trained on short chains. Use the same network to
    // order groups and their members for homogeneous longer chains.
    if (parts.length > 6) {
      const groups = [];
      for (let i = 0; i < parts.length; i += 6)
        groups.push(parts.slice(i, i + 6));
      return order(groups, link).flatMap((i) => {
        const group = groups[i];
        const positions = group.length === 1 ? [0] : order(group, link);
        return positions.map((j) => i * 6 + j);
      });
    }
    const done = parts.map(() => false),
      states = parts.map(() => new Float64Array(12)),
      indices = [];
    for (let step = 0; step < parts.length; step++) {
      const scores = parts.map((_, i) => {
        const x = new Float64Array(16);
        if (i > 0) x[k] = 1;
        if (i + 1 < parts.length) x[5 + k] = 1;
        x[10] = +!!done[i - 1];
        x[11] = +!!done[i + 1];
        x[12] = +done[i];
        states[i] = gru("order", x, states[i]);
        return done[i] ? -Infinity : linear(states[i], "order.score")[0];
      });
      const [next] = top(scores, 1);
      indices.push(next);
      done[next] = true;
    }
    return indices;
  }
  function instruct(q) {
    if (!ext) return null;
    const terms = [
      ...q.matchAll(
        /"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|“[^”]*”|‘[^’]*’|[\p{L}\p{N}]+|[^\s]/gu,
      ),
    ];
    if (!terms.length || terms.length > 24) return null;
    const quoted = (t) => t.length > 1 && /^["'“‘]/.test(t);
    const ids = terms.map(
      ([t]) =>
        vocabulary.get(
          quoted(t)
            ? "<quoted>"
            : /^\d+$/.test(t)
              ? "<number>"
              : t.toLowerCase(),
        ) ?? 1,
    );
    if (ids.every((i) => i === 1)) return null;
    const pool = new Float64Array(96),
      span = [];
    for (let i = 0; i < ids.length; i++) {
      const x = new Float64Array(72);
      for (let j = 0; j < 3; j++) {
        const a = (ids[i + j - 1] || 0) * 24;
        x.set(w["extra.emb.weight"].subarray(a, a + 24), 24 * j);
      }
      const h = linear(x, "extra.window").map((v) => Math.max(v, 0));
      for (let k = 0; k < 48; k++) {
        pool[k] = Math.max(pool[k], h[k]);
        pool[48 + k] += h[k] / ids.length;
      }
      if (linear(h, "extra.tag")[0] > 0) span.push(i);
    }
    const p = softmax(linear(pool, "extra.route")),
      [route] = top(p, 1);
    if (!route || p[route] < 0.85) return null;
    return emitInstruction(route, q, terms, span, quoted);
  }
  // The first metric classes and the recurrent route table refer to the
  // same functions. Back off to subwords for unfamiliar clauses only.
  function listMeaning(q, minConfidence) {
    const primary = meaning(q);
    if (primary?.confidence >= minConfidence) return primary;
    if (
      !sem ||
      !byte ||
      /[^a-z\s.,?!]/i.test(q) ||
      /\b(not|except|print|script|loop|display)\b/i.test(q)
    )
      return null;
    const m = metric(q);
    if (
      !m?.id ||
      m.id >= byte.firstNew ||
      m.length > 12 ||
      m.coverage < 0.4 ||
      m.similarity < 0.55 ||
      m.margin < 0.15
    )
      return null;
    const route = sem.routes[m.id - 1];
    if (primary && primary.confidence >= 0.5 && primary.route !== route)
      return null;
    return { route, metric: true };
  }
  function semantic(q, minConfidence = 0.75) {
    const match =
      minConfidence <= 0.75 ? listMeaning(q, minConfidence) : meaning(q);
    if (!match || (!match.metric && match.confidence < minConfidence))
      return null;
    const draft = emitInstruction(match.route, q, [], [], () => false);
    return draft && { ...draft, semantic: true };
  }
  function emitInstruction(route, q, terms, span, quoted) {
    const base = w["extra.goal"].subarray((route - 1) * 256, route * 256);
    let b = initial(),
      code = "",
      literal = false;
    for (let t = 0; t < 108; t++) {
      const { z, h, total } = step(base, b);
      const logits = linear(h, "extra.repair");
      for (let i = 0; i < z.length; i++) logits[i] += z[i];
      const [id] = top(logits, 1);
      if (!id)
        return code
          ? { code, literal, adapted: true, lessons: 0, length: t }
          : null;
      if (id === z.length + 1) {
        const numbers = terms.filter(([t]) => /^\d+$/.test(t));
        if (
          numbers.length !== 1 ||
          !/^(0|[1-9]\d{0,5})$/.test(numbers[0][0]) ||
          terms.some(([t]) => /^[+.\-*/]$/.test(t))
        )
          return null;
        code += (code.endsWith("*") ? " " : "") + numbers[0][0];
      } else if (id === z.length) {
        if (
          literal ||
          !span.length ||
          terms.some(([t]) => /^["'“”‘’;\n]$/.test(t))
        )
          return null;
        const first = terms[span[0]],
          last = terms[span.at(-1)];
        const raw = q.slice(first.index, last.index + last[0].length);
        const single = first === last && quoted(raw);
        if (terms.some(([t]) => quoted(t)) && !single) return null;
        const brackets = terms
          .filter(([t]) => /^[()]$/.test(t))
          .map(([t]) => t)
          .join("");
        if (brackets && (!single || brackets !== "()")) return null;
        code += single
          ? /^[“‘]/.test(raw)
            ? JSON.stringify(raw.slice(1, -1))
            : raw
          : JSON.stringify(raw);
        literal = true;
      } else code += meta.tokens[id];
      b = advance(b, id >= z.length ? 0 : id, 0, total);
    }
    return null;
  }
  // A separate alphabet shares Studio's routing, verification and lesson system.
  const byte = meta.bytes;
  const pieces = new Map(byte?.vocab.map((t, i) => [t, byte.slots?.[i] ?? i])),
    ignore = new Set(byte?.skip);
  if (byte)
    for (const [name, [scale, raw]] of Object.entries(byte.weights)) {
      const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
      w["utf." + name] = Float32Array.from(
        new Int8Array(bytes.buffer),
        (v) => v * scale,
      );
    }
  const rules =
    meta.selection && byte
      ? (typeof selectionRules === "function"
          ? selectionRules
          : require("./selection"))()
      : null;
  if (rules)
    for (const [name, [scale, raw]] of Object.entries(meta.selection.weights)) {
      const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
      w["selection." + name] = Float32Array.from(
        new Int8Array(bytes.buffer),
        (v) => v * scale,
      );
    }
  const dims = byte ? w["utf.keys"].length / (byte.byteTargets + 1) : 48;
  function embed(q) {
    const words = (q.toLowerCase().match(/[a-z]+|\d+/g) || []).filter(
      (t) => !ignore.has(t),
    );
    const v = new Float64Array(dims);
    let hits = 0;
    function add(t) {
      const k = pieces.get(t);
      if (k === undefined) return;
      for (let j = 0; j < v.length; j++) v[j] += w["utf.vectors"][dims * k + j];
    }
    words.forEach((t, i) => {
      if (pieces.has(t)) hits++;
      add(t);
      if (i) add(words[i - 1] + " " + t);
      if (t.length >= 4)
        for (let j = 0; j + 3 <= t.length; j++) add("~" + t.slice(j, j + 3));
    });
    return { key: unit(v), hits, words };
  }
  function metric(q) {
    if (!byte) return null;
    const { key, hits, words } = embed(q);
    const sims = Float64Array.from({ length: byte.byteTargets + 1 }, (_, i) =>
      dot(key, w["utf.keys"].subarray(dims * i, dims * i + dims)),
    );
    const [id, second] = top(sims, 2);
    return {
      key,
      id,
      hits,
      coverage: hits / Math.max(1, words.length),
      length: words.length,
      similarity: sims[id],
      margin: sims[id] - sims[second],
    };
  }
  function selectDraft(q, provided) {
    const selection = provided || rules?.parse(q);
    if (!selection || selection.reason) return selection;
    if (dims !== 48 || w["utf.read.bias"].length !== 80)
      return {
        reason: "Use the shared byte checkpoint to run the selection update.",
      };
    const { k, high, distinct } = selection;
    const control = w["selection.controls"];
    const key = unit(
      Float64Array.from(
        { length: dims },
        (_, i) =>
          control[i] +
          (k === 2 ? 1 : -1) * control[dims + i] +
          (high ? 1 : -1) * control[2 * dims + i] +
          (distinct ? 1 : -1) * control[3 * dims + i],
      ),
    );
    const d = emitBytes(key, false, true);
    if (
      !d ||
      !d.code.startsWith(
        k === 2 ? "def solve(data):\n" : "def solve(data, k):\n",
      ) ||
      /\b(?:sort|sorted)\b/.test(d.code)
    )
      return {
        reason: "The byte decoder could not satisfy the rank constraints.",
      };
    if (k !== 2 && k !== null)
      d.code = d.code.replace(
        "def solve(data, k):",
        "def solve(data):\n    k = " + k,
      );
    return {
      ...d,
      selection,
      trace: rules.trace(selection),
      length: d.code.length,
    };
  }
  function byteDraft(q, force = false) {
    const selection = selectDraft(q);
    if (selection) return selection;
    const m = metric(q);
    if (!m?.id || !m.hits) return null;
    if (
      !force &&
      (m.length > 16 ||
        m.similarity < 0.42 ||
        m.margin < 0.12 ||
        m.coverage < 0.4 ||
        /["'“”‘’]|\d|\b(?:print|display|loop|script|except|not)\b/i.test(q))
    )
      return null;
    const center = w["utf.keys"].subarray(dims * m.id, dims * m.id + dims);
    const key = unit(m.key.map((v, i) => v * 0.16 + center[i] * 0.84));
    const d = emitBytes(key, force, false);
    if (!d || (rules?.noSort(q) && /\b(?:sort|sorted)\b/.test(d.code)))
      return null;
    return { ...d, novel: m.id >= byte.firstNew };
  }
  // Both paths use the same byte embeddings and decoder. The optional
  // additive update only acts on requests with bound rank controls.
  function emitBytes(key, force, selection) {
    const ids = Array(12).fill(256),
      input = new Float64Array(168 + dims);
    input.set(
      key.map((v) => 6 * v),
      168,
    );
    const layer = (x, name) => {
      const out = linear(x, "utf." + name);
      if (!selection) return out;
      const prefix = "selection." + name;
      const delta = linear(linear(x, prefix + ".down"), prefix + ".up");
      return out.map((v, i) => v + delta[i]);
    };
    let worst = 1;
    for (let t = 0; t < 512; t++) {
      for (let j = 0; j < 12; j++) {
        const k = ids[t + j] * 12;
        input.set(w["utf.embed.weight"].subarray(k, k + 12), 12 * j);
        input[144 + j] = Math.sin(t / 1.45 ** j);
        input[156 + j] = Math.cos(t / 1.45 ** j);
      }
      const relu = (v) => Math.max(0, v);
      const logits = layer(
        layer(layer(input, "read").map(relu), "mix").map(relu),
        "emit",
      );
      const [id] = top(logits, 1);
      worst = Math.min(worst, softmax(logits)[id]);
      if (id === 256) {
        try {
          const code = new TextDecoder("utf-8", { fatal: true }).decode(
            Uint8Array.from(ids.slice(12)),
          );
          if (
            !code.startsWith("def solve(") ||
            !code.endsWith("\n") ||
            (!force && worst < 0.6)
          )
            return null;
          return {
            code,
            byte: true,
            length: t,
            lessons: 0,
          };
        } catch {
          return null;
        }
      }
      ids.push(id);
    }
    return null;
  }
  // Chat shares the writer's frozen text features, GRU kernel and output
  // projection code. Allocate its own int8 parameters only on first use.
  let chat;
  function dialogue() {
    if (chat) return chat;
    const d = meta.dialogue;
    if (!d || !byte || dims !== 48) throw Error("Missing dialogue checkpoint");
    for (const [name, [scale, raw]] of Object.entries({
      ...d.weights,
      ...meta.reader?.weights,
    })) {
      const bytes = Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
      w["chat." + name] = Float32Array.from(
        new Int8Array(bytes.buffer),
        (v) => v * scale,
      );
    }
    const dict = new Map(d.vocab.map((t, i) => [t, d.slots[i]]));
    const common = new Set(d.common);
    function row(name, i, n) {
      return w["chat." + name].subarray(i * n, i * n + n);
    }
    function classify(q) {
      const words = q.toLowerCase().match(/[a-z]+|[0-9]+/g) || [];
      const features = new Set(words);
      words.forEach((word, i) => {
        if (i) features.add(words[i - 1] + " " + word);
        if (word.length >= 4)
          for (let j = 0; j + 3 <= word.length; j++)
            features.add("~" + word.slice(j, j + 3));
      });
      const z = new Float64Array(48);
      function add(a, weight) {
        for (let j = 0; j < 48; j++) z[j] += weight * a[j];
      }
      for (const f of features)
        if (dict.has(f)) add(row("vectors", dict.get(f), 48), 1);
      embed(q).key.forEach((v, j) => add(row("projection", j, 48), v));
      const key = unit(z);
      const scores = Float64Array.from(d.routes, (_, i) =>
        dot(key, row("keys", i, 48)),
      );
      const [a, b] = top(scores, 2);
      const content = words.filter((t) => !common.has(t));
      const hits = content.filter((t) => dict.has(t)).length;
      return {
        label: d.routes[a],
        similarity: scores[a],
        margin: scores[a] - scores[b],
        hits,
        content,
        key,
      };
    }
    function generate(label, style = 0, slots = {}) {
      const k = d.labels.indexOf(label);
      if (k < 0 || ![0, 1, 2].includes(style))
        throw Error("Unknown dialogue context");
      const input = new Float64Array(128);
      input.set(row("topic.weight", k, 64), 40);
      input.set(row("style.weight", style, 24), 104);
      let hidden = new Float64Array(128),
        id = 0;
      const tokens = [];
      for (let j = 0; j < 96; j++) {
        input.set(row("word.weight", id, 40));
        hidden = gru("chat", input, hidden);
        [id] = top(linear(hidden, "chat.emit"), 1);
        if (!id)
          return tokens
            .join(" ")
            .replace(/ *<br> */g, "\n")
            .replace(/<(name|fact|subject)>/g, (_, s) => slots[s] ?? "");
        tokens.push(d.tokens[id]);
      }
      throw Error("The conversation decoder did not finish.");
    }
    function readSpan(q, sentence) {
      if (!meta.reader) return null;
      const input =
        typeof chatReaderInput === "function"
          ? chatReaderInput
          : require("./chat_tools").chatReaderInput;
      const { tokens, features, type } = input(q, sentence);
      if (
        !type ||
        tokens.length > 36 ||
        tokens.length < 2 ||
        /[,;!?]|\b(?:not|never|neither|nor|instead)\b/i.test(sentence)
      )
        return null;
      let h = new Float64Array(24);
      const left = features.map((x) => (h = gru("chat.left", x, h)));
      h = new Float64Array(24);
      const keep = [];
      for (let i = tokens.length - 1; i >= 0; i--) {
        h = gru("chat.right", features[i], h);
        const prob = softmax(linear([...left[i], ...h], "chat.score"))[1];
        if (prob > 0.1 && prob < 0.9) return null;
        if (prob >= 0.9) keep.unshift(i);
      }
      if (
        !keep.length ||
        keep.length > 6 ||
        keep.at(-1) - keep[0] + 1 !== keep.length
      )
        return null;
      const start = tokens[keep[0]],
        end = tokens[keep.at(-1)];
      const span = sentence.slice(start.index, end.index + end[0].length);
      if (q.toLowerCase().includes(span.toLowerCase())) return null;
      return span;
    }
    const parameters =
      Object.values(meta).reduce((n, x) => n + (x?.parameters || 0), 0) +
      (meta.binding?.weights.flat().length || 0) +
      (meta.binding?.bias.length || 0);
    const passage = meta.passage
      ? (typeof passageReader === "function"
          ? passageReader
          : require("./passage"))(meta.passage, w, gru, linear)
      : null;
    chat = { classify, generate, readSpan, parameters, passage };
    return chat;
  }
  let transducer;
  function translate(prompt) {
    if (!meta.program) return null;
    transducer ??= (
      typeof programWriter === "function" ? programWriter : require("./program")
    )(meta.program, w, gru, linear, softmax, top, dot);
    return transducer(prompt);
  }
  return {
    translate,
    dialogue,
    decode,
    metric,
    embed,
    byteDraft,
    selectDraft,
    selectionRules: rules,
    compatible,
    listMeaning,
    binding: meta.binding,
    semantic,
    meaning,
    order: sem ? order : null,
    instruct,
    retrieve,
    teach,
    features,
    plan,
  };
}
if (typeof module !== "undefined") module.exports = experienceWriter;
