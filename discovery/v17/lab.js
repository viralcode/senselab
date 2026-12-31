"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  const add = (el, tag, str = "", cl = "") => {
    let a = document.createElement(tag);
    a.textContent = str;
    a.className = cl;
    el.append(a);
    return a;
  };
  const button = (el, label, fn) => {
    const b = add(el, "button", label);
    b.type = "button";
    b.onclick = fn;
    return b;
  };
  const bytes = (s) => {
    let a = atob(s),
      v = new Uint8Array(a.length);
    for (let i = 0; i < a.length; i++) v[i] = a.charCodeAt(i);
    return v;
  };
  async function unpack(id) {
    const el = $(id),
      bin = bytes(el.textContent.trim());
    el.remove();
    return new Response(
      new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).json();
  }
  let rows,
    net,
    words,
    mem,
    vocab,
    stop,
    prev = [],
    prevWorks = [],
    task = 0;
  const incoming = {},
    stamp = { audio: 0, image: 0 };
  const desktop =
    location.hostname === "127.0.0.1" && location.protocol === "http:";
  const norm = (v) => {
    const n = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1;
    return v.map((k) => k / n);
  };
  const dot = (x, y) => x.reduce((a, b, i) => a + b * y[i], 0);
  const layer = (x, id, relu) => {
    const m = net.layers[id + ".weight"],
      b = net.layers[id + ".bias"];
    return range(m.shape[0]).map((i) => {
      let s = 0;
      for (let j = 0; j < x.length; j++) s += x[j] * m.data[i * x.length + j];
      let z = s * m.scale + b.data[i] * b.scale;
      return relu ? Math.max(0, z) : z;
    });
  };
  function infer(type, x) {
    const id = type === "image" ? "image" : "sound";
    return classify(norm(layer(layer(x, id + ".0", true), id + ".3", false)));
  }
  function classify(z) {
    const p = net.anchors.map((v) => Math.exp(16 * dot(v, z))),
      sum = p.reduce((a, b) => a + b),
      idx = p.indexOf(Math.max(...p));
    return { topic: net.topics[idx], prob: p[idx] / sum, z };
  }
  async function picture(blob) {
    const img = await createImageBitmap(blob);
    const c = document.createElement("canvas"),
      ctx = c.getContext("2d", { willReadFrequently: true });
    const ratio = Math.min(1, 1600 / Math.max(img.width, img.height));
    const w = (c.width = Math.max(1, Math.round(img.width * ratio))),
      h = (c.height = Math.max(1, Math.round(img.height * ratio)));
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    img.close();
    const d = ctx.getImageData(0, 0, w, h).data;
    let p = new Float32Array(w * h),
      n = 0;
    for (let i = 0; i < p.length; i++) {
      p[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
      if (p[i] > 128) n++;
    }
    let peak = 0;
    for (let i = 0; i < p.length; i++) {
      if (n > p.length / 2) p[i] = 255 - p[i];
      peak = Math.max(peak, p[i]);
    }
    const cut = Math.max(32, 0.45 * peak);
    let l = w,
      t = h,
      r = -1,
      b = -1;
    for (let i = 0; i < p.length; i++)
      if (p[i] > cut) {
        let x = i % w,
          y = Math.floor(i / w);
        l = Math.min(l, x);
        r = Math.max(r, x);
        t = Math.min(t, y);
        b = Math.max(b, y);
      }
    if (r - l < 12 || b - t < 5)
      throw Error("I could not find a printed word in this image.");
    return range(1024).map(
      (i) =>
        p[
          w *
            (t + Math.floor(((Math.floor(i / 64) + 0.5) * (b - t + 1)) / 16)) +
            l +
            Math.floor((((i % 64) + 0.5) * (r - l + 1)) / 64)
        ] / 255,
    );
  }
  async function spectrum(blob) {
    const data = await blob.arrayBuffer();
    let a, sr;
    const dv = new DataView(data);
    if (
      data.byteLength > 44 &&
      dv.getUint32(0) === 0x52494646 &&
      dv.getUint32(36) === 0x64617461 &&
      dv.getUint16(20, true) === 1 &&
      dv.getUint16(22, true) === 1 &&
      dv.getUint16(34, true) === 16
    ) {
      sr = dv.getUint32(24, true);
      a = new Int16Array(data, 44, Math.floor((data.byteLength - 44) / 2));
    } else {
      const ctx = new OfflineAudioContext(1, 44100, 44100);
      const audio = await ctx.decodeAudioData(data);
      a = audio.getChannelData(0);
      sr = audio.sampleRate;
    }
    if (!sr || sr < 1000 || a.length / sr > 6 || a.length / sr < 0.08)
      throw Error("Please use a clip of one word, under 6 seconds.");
    const signal = [];
    let max = 0;
    for (let i = 0; i < a.length - 1; i += sr / 8000) {
      const j = Math.floor(i),
        s = a[j] + (i - j) * (a[j + 1] - a[j]);
      signal.push(s);
      max = Math.max(max, Math.abs(s));
    }
    if (!max) throw Error("The audio is silent.");
    const first = signal.findIndex((v) => Math.abs(v) > 0.055 * max),
      last = signal.findLastIndex((v) => Math.abs(v) > 0.055 * max);
    const hann = range(256).map(
      (i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 255),
    );
    const cos = range(256).map((i) => Math.cos((2 * Math.PI * i) / 256));
    let power = [];
    for (let t = 0; t < 32; t++) {
      const k = first + Math.round(((last - first + 1) * t) / 31) - 128;
      const frame = hann.map((w, i) =>
        k + i < first || k + i > last ? 0 : (w * signal[k + i]) / max,
      );
      let bin = 0;
      for (let f = 0; f < 128; f++) {
        let re = 0,
          im = 0;
        for (let j = 0; j < 256; j++) {
          re += frame[j] * cos[(f * j) & 255];
          im += frame[j] * cos[(f * j + 64) & 255];
        }
        bin += re * re + im * im;
        if (f % 4 === 3) {
          power.push(Math.log(0.01 + bin / 4));
          bin = 0;
        }
      }
    }
    const mu = power.reduce((s, v) => s + v, 0) / power.length;
    const sd = Math.sqrt(
      power.reduce((s, v) => s + (v - mu) ** 2, 0) / power.length,
    );
    return power.map((v) => (v - mu) / (sd + 1e-6));
  }
  function clearInput(k) {
    ++stamp[k];
    delete incoming[k];
    $(k).value = "";
    showSignals();
  }
  function showSignals() {
    const el = $("signals");
    el.replaceChildren();
    for (let [key, m] of Object.entries(incoming)) {
      const r = add(el, "div", key === "image" ? "Image · " : "Audio · ");
      if (m.busy) add(r, "span", "Computing…");
      else if (m.error) add(r, "span", m.error);
      else
        add(
          r,
          "span",
          m.topic +
            " · model score " +
            (m.prob * 100).toFixed(1) +
            "%" +
            (m.prob < 0.6 ? " · too uncertain" : ""),
        );
      button(r, "Remove", () => clearInput(key)).className = "ghost";
    }
    $("warning").textContent = problem();
  }
  function problem() {
    const a = Object.values(incoming);
    if (a.some((m) => m.busy)) return "Reading your input…";
    if (a.some((m) => m.error || m.prob < 0.6))
      return "Please replace or remove the uncertain input.";
    if (a.length === 2 && a[0].topic !== a[1].topic)
      return "The image and audio disagree. Remove one input or try again with the same word.";
    return "";
  }
  async function sense(k, file) {
    if (!file) return;
    const seq = ++stamp[k];
    incoming[k] = { busy: true };
    showSignals();
    try {
      if (file.size > 5e6) throw Error("Please use a file under 5 MB.");
      const x = await (k === "image" ? picture(file) : spectrum(file));
      if (stamp[k] !== seq) return;
      incoming[k] = infer(k, x);
    } catch (e) {
      if (stamp[k] !== seq) return;
      incoming[k] = { error: e.message || "Could not decode this file." };
    }
    showSignals();
  }
  const aliases = {
    legends: "legends of the jews",
    antiquities: "antiquities of the jews",
    wars: "wars of the jews",
    yoga: "yoga sutras?(?: of patanjali)?",
    ramanuja: "(?:vedanta sutras? with )?ramanuja",
    sankara: "(?:vedanta sutras? with )?(?:sankaracarya|shankara)",
    vishnu: "vishnu purana",
    shinran: "buddhist psalms",
    diamond: "diamond sutra",
    jataka: "(?:buddhist birth stories|jataka)",
    samurai: "religion of the samurai",
    chuang: "chuang tzu|zhuangzi",
    shinto: "shinto,? the way of the gods",
    mystics: "mystics of islam",
    medieval: "medieval arabia",
    city: "city of god",
    summa: "summa theologica",
    german: "german mystics",
    kalevala: "kalevala",
    meditations: "(?:meditations of )?marcus aurelius",
    egyptian: "egyptian literature",
    fathers: "(?:writings of the )?apostolic fathers",
    needs: "book of needs",
    kingdoms: "(?:record of )?buddhist kingdoms",
    korean: "korean buddhism",
    japan: "shinto,? the ancient religion of japan",
    oldlegends: "legends of old testament characters",
    splendour: "splendour of asia",
    kabir: "(?:songs of )?kabir",
    jainas: "(?:on the indian sect of the )?jainas",
    essence: "essence of buddhism",
    saints: "mystics and saints of islam",
    notes: "notes on islam",
    catechism: "buddhist catechism",
    arabian: "arabian wisdom",
    jami: "(?:persian mystics,? )?jami",
    kashf: "kashf al[- ]mahjub",
    philosophy: "history of philosophy in islam",
    sketch: "hinduism and buddhism",
    sikhs: "sketch of the sikhs",
    mahayana: "outlines of mahayana buddhism",
    faithislam: "faith of islam",
    varieties: "varieties of religious experience",
    orthodoxy: "orthodoxy",

    bible: "(?:world english )?bible|biblical|christian bible",
    quran: "qur['’]?an|koran",
    gita: "(?:bhagavad |bhagavad[- ]?)?gita",
    upanishads: "upanishads?",
    dhp: "dhammapada",
    tao: "tao te ching|dao de jing",
    analects: "analects",
    vedas: "vedic hymns|vedas?",
    avesta: "(?:zend[- ])?avesta",
    buddha: "life of buddha",
    hebraic: "hebraic literature",
    mormon: "(?:book of )?mormon",
    ramayana: "ramayana",
    maha: "mahabharata",
    egypt: "(?:egyptian )?book of the dead",
    popol: "popol vuh",
    table: "table[- ]talk of mohammad",
    rumi: "rumi",
    enoch: "(?:1 )?enoch",
    confessions: "confessions",
    imitation: "imitation of christ",
    carus: "gospel of buddha",
  };
  const names = {},
    edition = {},
    counts = {};
  const plain = (s) =>
    (s.toLowerCase().match(/[a-z]+/g) || []).filter((w) => w.length > 1);
  const ignore = new Set(
    "compare compares comparing comparison contrast tell explain discuss teach teachings teaches saying say says said mention mentions meaning theme view idea concept topic words word verse verses sources source look read reading show search find passages passage quote quotes texts text religious religion scriptures scripture speak speaks describe describes description think book books different similar similarities differences according overcome dealing deal learn question example examples include result results about reference references using given share shared story guidance understand summarize give please answer does did help religions religion traditions texts scriptures versus vs respective perspective perspectives relate related connection compared comparision".split(
      " ",
    ),
  );
  function interpret(prompt) {
    const sources = [];
    let p = prompt.toLowerCase();
    for (const [k, exp] of Object.entries(aliases)) {
      const regex = new RegExp("\\b(?:" + exp + ")\\b", "gi");
      if (regex.test(p)) {
        sources.push(k);
        p = p.replace(regex, " ");
      }
    }
    const paired =
      /\bboth\b/i.test(prompt) ||
      /\bthese (?:two |three )?(?:works|texts|traditions|religions|sources|books)\b/i.test(
        prompt,
      );
    if (!sources.length && paired && prevWorks.length > 1)
      sources.push(...prevWorks);
    let query = plain(p).filter((w) => !stop.has(w) && !ignore.has(w));
    if (
      sources.includes("bible") &&
      query.includes("ark") &&
      query.some((v) => ["flood", "noah"].includes(v)) &&
      !query.includes("covenant")
    )
      query = query.map((v) => (v === "ark" ? "ship" : v));
    if (
      !query.length &&
      !Object.keys(incoming).length &&
      (sources.length || /compar|contrast|across|differ/i.test(prompt)) &&
      prev.length
    )
      query = prev.slice();
    const terms = [
      ...new Set([...query, ...Object.values(incoming).map((v) => v.topic)]),
    ].slice(0, 16);
    const inferred = Object.values(incoming);
    const fused = inferred.length
      ? classify(
          norm(range(64).map((i) => inferred.reduce((s, v) => s + v.z[i], 0))),
        )
      : null;
    const vec = new Float32Array(64);
    for (let word of terms) {
      let idx = vocab.get(word);
      if (!idx) continue;
      const idf = net.idf[idx];
      for (let j = 0; j < 64; j++) vec[j] += (idf * words[idx * 64 + j]) / 191;
    }
    if (fused) for (let j = 0; j < 64; j++) vec[j] += 1.3 * fused.z[j];
    return {
      terms,
      q: norm(vec),
      keys:
        sources.length > 1
          ? sources
          : $("source").value
            ? [$("source").value]
            : sources,
      paired,
      compare:
        paired ||
        sources.length > 1 ||
        /compar|across|contrast|differ|\bvs\b|versus/i.test(prompt),
      factual:
        /^(?:who|whose|where|when|how (?:many|much|long|old)|which (?:city|town|person|man|king|place)|what (?:year|number|city|name|person))\b/i.test(
          prompt,
        ),
    };
  }
  const ref = (row) =>
    row[1] === "WEB"
      ? row[2] + " – " + row[3]
      : "Edition " + row[1] + " · lines " + row[2] + "–" + row[3];
  async function search({ terms, q, keys, compare, factual }, prompt) {
    const scores = [],
      required = new Set(keys);
    const weights = terms.map((t) => net.idf[vocab.get(t)] || 4);
    const sum = weights.reduce((a, b) => a + b, 0);
    const regex = terms.map((t) => new RegExp("\\b" + t + "\\b", "gi"));
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      if (required.size && !required.has(row[0])) continue;
      const s = row[4] + " " + row[5];
      let match = 0;
      for (let j = 0; j < terms.length; j++) {
        let n = s.match(regex[j])?.length || 0;
        if (n) match += weights[j] * (1 + 0.16 * Math.min(3, n - 1));
      }
      let sem = 0;
      for (let j = 0; j < 64; j++) sem += mem[i * 64 + j] * q[j];
      sem /= 191;
      if (match)
        scores.push({ i, row, s, match, sem, score: match / sum + 0.85 * sem });
    }
    scores.sort((a, b) => b.score - a.score);
    if (!scores.some((x) => x.match)) return [];
    if (desktop) {
      const pool = [];
      for (const k of keys.length ? keys : [""]) {
        let count = 0;
        for (const item of scores) {
          if (!item.match || (k && item.row[0] !== k)) continue;
          if (count++ >= Math.floor(96 / Math.max(1, keys.length))) break;
          pool.push(item);
        }
      }
      if (pool.length) {
        const result = await ask({
          action: "rerank",
          q: (prompt + " " + terms.join(" ")).slice(0, 710),
          ids: pool.map((v) => v.i),
        });
        for (let i = 0; i < pool.length; i++)
          pool[i].score += 2.0 * result.scores[i];
        scores.sort((a, b) => b.score - a.score);
      }
    }
    // Keep the learned retrieval order, with a small preference for readable,
    // topic-covering spans over incidental headings or names.
    const ranked = [],
      perWork = new Map();
    for (const item of scores) {
      let k = item.row[0],
        count = perWork.get(k) || 0;
      if (count >= 12) continue;
      perWork.set(k, count + 1);
      const choice = Evidence.spans(item.s, terms)[0];
      item.focus = choice;
      const title = item.s
        .split(" ")
        .filter(
          (v, i, t) =>
            terms.includes(v.toLowerCase()) &&
            i >= 2 &&
            t[i - 1] === "of" &&
            /^[A-Z]/.test(v) &&
            /^[A-Z]/.test(t[i - 2]),
        ).length;
      item.selection =
        item.score +
        (choice ? 0.24 * Math.min(4, choice.score) : -0.65) -
        Math.min(title * 0.4, 1.15);
      ranked.push(item);
    }
    ranked.sort((a, b) => b.selection - a.selection);
    if (compare) {
      const targets = keys.length
        ? keys
        : [
            ...new Set(ranked.filter((i) => i.focus).map((i) => i.row[0])),
          ].slice(0, 4);
      return targets
        .map(
          (k) =>
            ranked.find((i) => i.row[0] === k && i.focus) ||
            ranked.find((i) => i.row[0] === k),
        )
        .filter(Boolean);
    }
    return (factual ? scores : ranked).slice(0, 6);
  }
  function catalogLink(el, r) {
    const info = edition[r[1]];
    const a = add(el, "a", ref(r));
    a.target = "_blank";
    a.rel = "noopener";
    a.href = info[2];
    return a;
  }
  async function ask(payload) {
    const r = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw Error("Local model request failed.");
    return r.json();
  }
  let tiny;
  async function localReading(list, parsed, prompt, help) {
    const note = add(help, "p", "Reading the passages with BERT Tiny…");
    try {
      if (!tiny)
        tiny = Promise.all(
          ["qa", "domain"].map((id) => unpack(id).then(makeReader)),
        );
      const [reader, specialist] = await tiny,
        predictions = [];
      for (const [i, r] of list.entries()) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (!note.isConnected) return;
        const general = reader(prompt, r.s),
          domain = specialist(prompt, r.s);
        const agree = general.text.toLowerCase() === domain.text.toLowerCase();
        // Margins compare a span to the null answer. These related checkpoints
        // have different score scales and do not constitute independent sources.
        domain.margin /= 3;
        const margin = 0.65 * general.margin + 0.35 * domain.margin;
        if (agree) {
          predictions.push({
            text: domain.text,
            start: domain.start,
            i,
            margin,
            agree,
            source: "Both readers",
          });
        } else {
          for (const [p, source] of [
            [domain, "Book reader"],
            [general, "General reader"],
          ]) {
            if (p.margin > 0)
              predictions.push({
                text: p.text,
                start: p.start,
                i,
                margin: margin * 0.65 + 0.35 * p.margin - 0.65,
                agree: false,
                source,
              });
          }
        }
      }
      const result = selectAnswer(predictions, list, parsed, prompt);
      if (!result) {
        note.textContent =
          "The reader could not confirm a short answer. Check the passages below.";
        return;
      }
      note.remove();
      add(help, "strong", result.text);
      const citation = add(
        help,
        "a",
        names[list[result.i].row[0]] + " · " + ref(list[result.i].row),
      );
      citation.href = "#passage-" + result.i;
      add(
        help,
        "small",
        result.source + " selected this phrase. Check the source in context.",
      );
    } catch (e) {
      note.textContent = "Reader unavailable. " + e.message;
    }
  }
  function selectAnswer(predictions, list, parsed, prompt) {
    const q = prompt.toLowerCase(),
      terms = parsed.terms;
    const namesInQuestion = (prompt.match(/\b[A-Z][a-z]+\b/g) || [])
      .map((t) => t.toLowerCase())
      .filter((t) => terms.includes(t));
    let best = null;
    for (const {
      text: span,
      start: at,
      i,
      margin,
      agree,
      source,
    } of predictions) {
      if (!Number.isInteger(at)) continue;
      const line = list[i].s;
      // Preserve a coordinated duration if the end head cut off its second part.
      const tail = line.slice(at + span.length);
      const extension =
        /^how long\b/.test(q) &&
        /\b(?:hours?|days?|weeks?|months?|years?|nights?)$/i.test(span)
          ? tail.match(
              /^ and [a-z]+(?: [a-z]+)? (?:hours?|days?|weeks?|months?|years?|nights?)\b/i,
            )?.[0] || ""
          : "";
      const text = span + extension;
      if (
        !(margin > 0) ||
        text.length < 2 ||
        text.split(" ").length > 12 ||
        q.includes(text.toLowerCase())
      )
        continue;
      const end = at + text.length;
      if (line.slice(at, end) !== text) continue;
      if (
        at < 0 ||
        (at && list[i].s[at - 1] !== " ") ||
        (end < list[i].s.length && list[i].s[end] !== " ")
      )
        continue;
      const context = plain(
        list[i].s.slice(0, at).split(" ").slice(-15).join(" ") +
          " " +
          list[i].s.slice(end).split(" ").slice(0, 15).join(" "),
      );
      const count = terms.filter((t) => context.includes(t)).length;
      if (!count || count < Math.ceil(terms.length * 0.5)) continue;
      if (namesInQuestion.some((t) => !plain(line).includes(t))) continue;
      const needle = " " + text.toLowerCase() + " ";
      const support = list.filter((r) =>
        (" " + r.s.toLowerCase() + " ").includes(needle),
      ).length;
      if (
        /^(?:who|whose)\b/.test(q) &&
        ((!agree && support < 2) || !/^[A-Z]/.test(text))
      )
        continue;
      if (
        /^(?:who|whose)\b/.test(q) &&
        !/^[A-Z][\w’'-]*(?: (?:of|the|[A-Z][\w’'-]*)){0,3}$/.test(text)
      )
        continue;
      if (
        /^where\b/.test(q) &&
        !/^[A-Z]/.test(text.replace(/^(?:the|in|at|on) /i, ""))
      )
        continue;
      // A named place should be near a locative phrase in this occurrence.
      if (
        /^where\b/.test(q) &&
        !/\b(?:at|in|into|to|from|on|near|by|outside|within|beside|through)(?: the)? $/i.test(
          line.slice(0, at),
        ) &&
        !/^(?:at|in|on|from|near|to|by)\b/i.test(text)
      )
        continue;
      if (
        /^how long\b/.test(q) &&
        !/\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|nights?|ages?|generations?|forever)\b/i.test(
          text,
        )
      )
        continue;
      const score =
        Math.min(5, margin) +
        count +
        (agree ? 1 : 0) -
        0.25 * i +
        0.35 * Math.min(support, 3);
      if (!best || score > best.score)
        best = {
          text,
          i,
          score,
          source: extension ? "The reader and duration check" : source,
        };
    }
    return best;
  }
  async function display(list, parsed, prompt) {
    const panel = $("hits"),
      used = list.map((v) => v.row[0]);
    const missing = parsed.keys.filter((k) => !used.includes(k));
    const headline = add(panel, "div", "", "output");
    add(headline, "div", "Matched terms · " + parsed.terms.join(" · "), "tag");
    add(
      headline,
      "h2",
      list.length === 1
        ? "One matching passage"
        : list.length + " matching passages",
    );
    if (missing.length)
      add(
        headline,
        "p",
        "No direct term match in " +
          missing.map((k) => names[k]).join(", ") +
          ".",
      );
    const planned = Evidence.plan(
      list,
      parsed.terms,
      parsed.keys,
      parsed.compare,
    );
    const help = add(headline, "div", "", "note");
    function showEvidence(entries, complete) {
      help.replaceChildren();
      if (!complete) {
        add(
          help,
          "strong",
          parsed.compare
            ? "Insufficient evidence for this comparison."
            : "No short passage covers all the requested terms.",
        );
        const absent = planned.missing.map((k) => names[k]);
        add(
          help,
          "p",
          absent.length
            ? "Missing support in " +
                absent.join(", ") +
                ". Try another wording or select a different source."
            : "Check the passages below or narrow the question.",
        );
        return;
      }
      add(help, "strong", parsed.compare ? "Passage comparison" : "In context");
      if (parsed.compare)
        add(
          help,
          "p",
          Evidence.summary(entries, parsed.terms, names),
          "synthesis",
        );
      for (const e of entries) {
        const section = add(help, "div", "", "evidence");
        const source = add(
          section,
          "a",
          names[e.work] + " · " + ref(list[e.position].row),
        );
        source.href = "#passage-" + e.position;
        add(section, "div", "“" + e.quote + "”", "quote");
      }
      add(
        help,
        "small",
        "Selected wording from the passages below. These excerpts can omit context.",
      );
    }
    if (!parsed.factual || parsed.compare)
      showEvidence(planned.selected, planned.complete);
    else {
      const result = add(help, "div", "", "factual");
      await localReading(list, parsed, prompt, result);
    }
    if (desktop && ((parsed.factual && !parsed.compare) || planned.complete)) {
      const send = button(help, "Ask the local reader", async () => {
        send.disabled = true;
        const feedback = add(help, "p", "Reading the matched passages…");
        try {
          const r = await ask({
            action: "answer",
            q: prompt || parsed.terms.join(" "),
            terms: parsed.terms,
            compare: parsed.compare,
            works: parsed.keys,
            ids: list.map((v) => v.i),
            choices: list.map((item) =>
              Evidence.spans(item.s, parsed.terms)
                .slice(0, 4)
                .map(({ a, b }) => [a, b]),
            ),
          });
          if (r.evidence) {
            const entries = r.evidence.map(({ position, text }) => {
              const item = list[position];
              if (
                !item ||
                !(" " + item.s + " ").includes(" " + text + " ") ||
                !Evidence.has(text, parsed.terms)
              )
                throw Error("Could not verify the evidence.");
              return {
                position,
                work: item.row[0],
                quote: text,
                label: Evidence.role(text, parsed.terms),
              };
            });
            const covered = new Set(entries.map((e) => e.work));
            const complete = parsed.compare
              ? covered.size >= 2 && parsed.keys.every((k) => covered.has(k))
              : entries.length === 1;
            showEvidence(entries, complete);
            if (complete) add(help, "small", " · Ranked by the local reader");
          } else if (r.text && !parsed.compare) {
            feedback.remove();
            add(
              help,
              "strong",
              (r.agreement
                ? "FLAN and BERT agree · passage "
                : "FLAN · passage ") +
                (r.position + 1) +
                " · " +
                r.text,
            );
            add(
              help,
              "p",
              "Check that the quoted words answer the question in context.",
            );
          } else
            feedback.textContent =
              "The local reader could not confirm an answer.";
        } catch (e) {
          feedback.textContent = e.message;
        } finally {
          send.remove();
        }
      });
    }
    list.forEach(({ i, row, s, sem, score, match }, j) => {
      const card = add(panel, "article");
      card.id = "passage-" + j;
      const head = add(card, "div", "", "row");
      add(head, "h3", j + 1 + ". " + names[row[0]]);
      catalogLink(head, row);
      add(
        card,
        "small",
        edition[row[1]][1].split(" • ")[1] || edition[row[1]][1],
      );
      const quote = add(card, "blockquote");
      const fragments = s.split(/([a-z]+)/gi);
      for (const frag of fragments) {
        if (parsed.terms.includes(frag.toLowerCase())) add(quote, "mark", frag);
        else quote.append(document.createTextNode(frag));
      }
      const foot = add(card, "div", "", "row");
      add(
        foot,
        "small",
        "Neural similarity " +
          sem.toFixed(3) +
          " · combined score " +
          score.toFixed(3),
      );
      if (desktop) {
        const tokens = s.split(" ");
        const cue = tokens
          .slice(0, 51)
          .find((w) => parsed.terms.includes(w.toLowerCase()));
        if (cue) {
          const b = button(foot, "Generate short extract", async () => {
            b.disabled = true;
            const out = add(card, "p", "Generating locally…");
            try {
              const reply = await ask({ action: "extract", id: i, cue });
              out.textContent = reply.text
                ? "Verified extract · " + reply.text
                : "The generated extract could not be matched to the passage.";
            } catch (e) {
              out.textContent = e.message;
            } finally {
              b.remove();
            }
          });
        }
      }
    });
  }

  function lookup(prompt) {
    const req = prompt
      .toLowerCase()
      .match(/\b([123]?\s*[a-z]+(?: of solomon)?)\s+(\d{1,3}):(\d{1,3})\b/);
    if (!req || ($("source").value && $("source").value !== "bible"))
      return false;
    const titles =
      "genesis exodus leviticus numbers deuteronomy joshua judges ruth 1samuel 2samuel 1kings 2kings 1chronicles 2chronicles ezra nehemiah esther job psalms proverbs ecclesiastes songofsolomon isaiah jeremiah lamentations ezekiel daniel hosea joel amos obadiah jonah micah nahum habakkuk zephaniah haggai zechariah malachi matthew mark luke john acts romans 1corinthians 2corinthians galatians ephesians philippians colossians 1thessalonians 2thessalonians 1timothy 2timothy titus philemon hebrews james 1peter 2peter 1john 2john 3john jude revelation".split(
        " ",
      );
    const codes =
      "GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC SOL ISA JER LAM EZE DAN HOS JOE AMO OBA JON MIC NAH HAB ZEP HAG ZEC MAL MAT MAR LUK JOH ACT ROM 1CO 2CO GAL EPH PHI COL 1TH 2TH 1TI 2TI TIT PHM HEB JAM 1PE 2PE 1JO 2JO 3JO JUD REV".split(
        " ",
      );
    const name = req[1].replace(/\s/g, "").replace(/^psalm$/, "psalms");
    const code =
      codes[titles.indexOf(name)] ||
      codes.find((k) => k.toLowerCase() === name);
    if (!code) return false;
    const num = (s) => {
      const [a, b] = s.split(" ")[1].split(":").map(Number);
      return a * 1000 + b;
    };
    const target = +req[2] * 1000 + +req[3];
    const list = rows.filter(
      (r) =>
        r[0] === "bible" &&
        r[2].startsWith(code + " ") &&
        num(r[2]) <= target &&
        num(r[3]) >= target,
    );
    $("status").textContent = list.length
      ? "Reference lookup · The windows include surrounding verses."
      : "No matching window in this edition.";
    for (const r of list) {
      const card = add($("hits"), "article");
      add(card, "h3", names.bible);
      catalogLink(card, r);
      add(card, "blockquote", r[4] + " " + r[5]);
    }
    return true;
  }
  function disambiguate(parsed) {
    if (
      !parsed.terms.includes("ark") ||
      parsed.keys.length > 1 ||
      (parsed.keys.length === 1 && !parsed.keys.includes("bible")) ||
      parsed.terms.some((w) =>
        ["covenant", "flood", "noah", "ship", "holy", "testimony"].includes(w),
      )
    )
      return false;
    const box = add($("hits"), "div", "", "note");
    add(box, "h3", "Which ark do you mean?");
    add(
      box,
      "p",
      "The World English Bible uses “ship” in the flood story. A search for “ark” can instead retrieve the Ark of the Covenant.",
    );
    const g = add(box, "div", "", "group");
    for (const [title, q] of [
      ["Flood story", "Who made the ship in the Bible flood story?"],
      [
        "Ark of the Covenant",
        "What does the Bible say about the Ark of the Covenant?",
      ],
    ]) {
      button(g, title, () => {
        $("prompt").value = q;
        run();
      });
    }
    $("status").textContent =
      "Edition vocabulary note · Choose a meaning to search.";
    return true;
  }
  function run() {
    const prompt = $("prompt").value.trim(),
      issue = problem();
    const seq = ++task;
    $("hits").replaceChildren();
    $("warning").textContent = issue;
    if (issue) return;
    if (!Object.keys(incoming).length && lookup(prompt)) return;
    const parsed = interpret(prompt);
    if (parsed.paired && parsed.keys.length < 2) {
      button($("hits"), "Use the Bible and the Qur’an", () => {
        $("prompt").value = prompt + " in the Bible and the Quran";
        run();
      });
      $("status").textContent =
        "Name both works to compare, for example the Bible and the Quran.";
      return;
    }
    if (parsed.compare && parsed.keys.length === 1) {
      $("status").textContent =
        "Name a second work or select All 66 collections to compare across sources.";
      return;
    }
    if (disambiguate(parsed)) return;
    if (!parsed.terms.length) {
      $("warning").textContent =
        "Add a topic, a printed word or a spoken word to search.";
      return;
    }
    const button = $("submit");
    button.disabled = true;
    $("status").textContent = "Ranking passages on this device…";
    setTimeout(async () => {
      try {
        if (seq !== task) return;
        const resolved =
          parsed.paired && parsed.keys.length > 1
            ? "Compare " +
              parsed.terms.join(" ") +
              " in the " +
              parsed.keys.map((k) => names[k]).join(" and the ")
            : prompt;
        const list = await search(parsed, resolved);
        if (seq !== task) return;
        if (!list.length) {
          $("status").textContent =
            "No direct match found. Try a different word or a broader collection.";
          return;
        }
        prev = parsed.terms.slice();
        prevWorks = parsed.keys.length
          ? parsed.keys.slice()
          : [...new Set(list.map((v) => v.row[0]))];
        $("status").textContent =
          (parsed.keys.length
            ? parsed.keys.map((k) => names[k]).join(" · ")
            : "All collections") +
          " · Ranked source excerpts. Scores are relative, not factual certainty.";
        await display(list, parsed, resolved);
      } catch (e) {
        $("warning").textContent = e.message;
      } finally {
        button.disabled = false;
      }
    }, 25);
  }
  function reset() {
    ++task;
    prev = [];
    prevWorks = [];
    $("hits").replaceChildren();
    $("source").value = "";
    $("prompt").value = "";
    clearInput("image");
    clearInput("audio");
    $("status").textContent = "Session cleared.";
    $("prompt").focus();
  }
  async function init() {
    const data = await unpack("corpus");
    const params = await unpack("weights");
    rows = data;
    net = params;
    for (const [name, v] of Object.entries(net.layers))
      v.data = new Int8Array(bytes(v.data).buffer);
    const txt = net.layers.text;
    net.anchors = net.topics.map((w, i) =>
      norm(Array.from(txt.data.slice(i * 64, i * 64 + 64))),
    );
    mem = new Int8Array(bytes(net.memory).buffer);
    words = new Int8Array(bytes(net.words).buffer);
    delete net.memory;
    delete net.words;
    if (
      mem.length !== rows.length * 64 ||
      words.length !== net.vocab.length * 64
    )
      throw Error("Index size mismatch");
    vocab = new Map(net.vocab.map((w, i) => [w, i]));
    stop = new Set(net.stop);
    for (const row of rows) counts[row[0]] = (counts[row[0]] || 0) + 1;
    for (const d of sources) {
      const k = d[0],
        id = k === "bible" ? "WEB" : d[2].split("/").at(-2);
      edition[id] = d;
      if (!names[k]) {
        names[k] =
          {
            maha: "Mahabharata",
            legends: "Legends of the Jews",
            city: "City of God",
            sketch: "Hinduism and Buddhism",
            summa: "Summa Theologica",
          }[k] || d[1].split(" • ")[0];
        add($("source"), "option", names[k]).value = k;
      }
      const a = add(add($("catalog"), "p"), "a", d[1]);
      a.href = d[2];
      a.target = "_blank";
      a.rel = "noopener";
    }
    $("state").textContent =
      rows.length.toLocaleString("en-US") +
      " passages · " +
      (desktop ? "Local reader" : "Offline");
    if (desktop)
      $("edition").textContent =
        "BERT Tiny and the desktop reader run on this computer. Ask it a question or generate a short extract. Comparisons require topic evidence in each requested work. The short extracts are checked against their passages. Check the context yourself.";
    $("topics").textContent = net.topics.join(" · ");
    for (const [word, example] of Object.entries(net.examples)) {
      const div = add($("examples"), "div", "", "row");
      const img = add(div, "img");
      img.src = "data:image/png;base64," + example.png;
      img.alt = "Printed " + word;
      button(div, "Use image", () =>
        sense("image", new Blob([bytes(example.png)], { type: "image/png" })),
      );
      const audio = add(div, "audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = "data:audio/wav;base64," + example.wav;
      button(div, "Use audio", () =>
        sense("audio", new Blob([bytes(example.wav)], { type: "audio/wav" })),
      );
    }
    for (const k of ["image", "audio"])
      $(k).onchange = (e) => sense(k, e.target.files[0]);
    $("form").onsubmit = (e) => {
      e.preventDefault();
      run();
    };
    $("prompt").onkeydown = (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        run();
      }
    };
    $("clear").onclick = reset;
    for (const b of document.querySelectorAll("[data-q]"))
      b.onclick = () => {
        reset();
        $("prompt").value = b.dataset.q;
        run();
      };
    $("submit").disabled = false;
  }
  init().catch((e) => {
    $("state").textContent = "Unable to load";
    $("warning").textContent =
      "Open the downloaded file in a recent browser. " + e.message;
  });
})();
