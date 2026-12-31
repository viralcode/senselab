"use strict";
(() => {
  const $ = (id) => document.getElementById(id),
    W = Worlds,
    L = Learning,
    R = Research;
  const pct = (p) => (100 * p).toFixed(1) + "%",
    mask = (x) => x.toString(2).padStart(6, "0").split("").reverse().join(""),
    seed = 201;
  let world = 1,
    x = 0,
    g,
    log = [],
    pair = null,
    advice = "",
    m,
    rand = W.rng(847);
  const add = (parent, tag, text, cl = "") => {
    const a = document.createElement(tag);
    a.textContent = text;
    a.className = cl;
    parent.append(a);
    return a;
  };
  const shape = (target, tag, attrs, text = "") => {
    const a = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) a.setAttribute(k, v);
    a.textContent = text;
    target.appendChild(a);
    return a;
  };
  const key = () => "senselab15-v1-" + world;
  function snapshot() {
    return { version: 1, world, x, controls: log.map((r) => r.x) };
  }
  function persist() {
    try {
      localStorage.setItem(key(), JSON.stringify(snapshot()));
      $("status").textContent = "● Saved on this device";
    } catch {
      $("status").textContent = "Session only · use Export";
    }
  }
  function train(input) {
    const r = W.observe(world, seed, input, log.length);
    const forecast = g.learn(r);
    const item = { ...r, p: forecast.p };
    log.push(item);
    return item;
  }
  function openWorld(id, saved) {
    if (
      saved &&
      (saved.version !== 1 ||
        saved.world !== id ||
        !Array.isArray(saved.controls) ||
        saved.controls.length > 3000 ||
        ![...saved.controls, saved.x].every(
          (v) => Number.isInteger(v) && v >= 0 && v < 64,
        ))
    )
      throw Error("Invalid experiment session.");
    world = id;
    $("world").value = id;
    m = W.meta[id];
    pair = null;
    log = [];
    x = saved?.x ?? 0;
    advice = "";
    g = new R.Guard(Math.imul(seed + 151, 857));
    for (const u of saved?.controls ?? []) train(u);
    $("contrast").replaceChildren();
    m.inputs.forEach((v, i) => (add($("contrast"), "option", v).value = i));
    $("answer").replaceChildren();
    $("message").textContent = "";
    render();
  }
  function load(id) {
    let data = null;
    try {
      data = JSON.parse(localStorage.getItem("senselab15-v1-" + id));
    } catch {}
    openWorld(id, data);
  }
  function options() {
    const used = new Set(
      log.slice(log.length - (log.length % 24)).map((t) => t.x),
    );
    return W.all.filter((i) => !used.has(i));
  }
  function choose() {
    const pool = options();
    switch ($("policy").value) {
      case "random":
        return pool[Math.floor(rand() * pool.length)];
      case "goal":
        return g.full.plan(x).x;
      case "learned":
        return R.propose(g.full, pool, policyWeights).x;
      default:
        return g.full.suggest(pool).x;
    }
  }
  function chart() {
    const plot = $("plot");
    plot.replaceChildren();
    const recent = log.slice(-32);
    for (let y of [12, 56, 100])
      shape(plot, "line", {
        x1: 10,
        y1: y,
        x2: 410,
        y2: y,
        stroke: "#d1dbd6",
        "stroke-dasharray": y === 56 ? "5 4" : "none",
      });
    const xy = (i) => 14 + (392 * i) / Math.max(7, recent.length - 1);
    if (!recent.length)
      shape(
        plot,
        "text",
        {
          x: 210,
          y: 47,
          "text-anchor": "middle",
          fill: "#5c766a",
          "font-size": 13,
        },
        "Run a trial to start the trace",
      );
    shape(plot, "polyline", {
      points: recent.map((r, i) => xy(i) + "," + (100 - 88 * r.p)).join(" "),
      stroke: "#287e63",
      fill: "none",
      "stroke-width": 2.4,
    });
    recent.forEach((r, i) => {
      shape(plot, "circle", {
        cx: xy(i),
        cy: 100 - 88 * r.y,
        r: 4,
        fill: r.trust < 0.9 ? "#da9a30" : "#184239",
      });
      shape(plot, "circle", {
        cx: xy(i),
        cy: 100 - 88 * r.p,
        r: 2.4,
        fill: "#287e63",
      });
    });
  }
  function graph() {
    const svg = $("mechanism"),
      net = g.full;
    svg.replaceChildren();
    const pos = net.nodes.map((e, i) => [
      220 + 155 * Math.cos((i * 2 * Math.PI) / net.nodes.length),
      77 + 55 * Math.sin((i * 2 * Math.PI) / net.nodes.length),
    ]);
    const ids = net.predict(x).fs.map((v) => v.e.id);
    net.nodes.forEach((a, i) =>
      net.nodes.forEach((b, j) => {
        if (i === j) return;
        const [s, t] = pos[i],
          [u, v] = pos[j],
          w = a.links[b.id],
          l = Math.hypot(u - s, v - t);
        const dx = (u - s) / l,
          dy = (v - t) / l;
        const endX = u - 23 * dx - 4 * dy,
          endY = v - 23 * dy + 4 * dx,
          col = w < 0 ? "#ba602b" : "#408b72";
        shape(svg, "line", {
          x1: s - dy * 4,
          y1: t + dx * 4,
          x2: endX,
          y2: endY,
          stroke: col,
          "stroke-width": 1 + 4 * Math.abs(Math.tanh(w)),
          opacity: 0.74,
        });
        shape(svg, "polygon", {
          points: [
            [endX, endY],
            [endX - 8 * dx + 4 * dy, endY - 8 * dy - 4 * dx],
            [endX - 8 * dx - 4 * dy, endY - 8 * dy + 4 * dx],
          ].join(" "),
          fill: col,
        });
      }),
    );
    net.nodes.forEach((a, i) => {
      let [cx, cy] = pos[i],
        active = ids.includes(a.id);
      shape(svg, "circle", {
        cx,
        cy,
        r: 20,
        fill: active ? "#163f35" : "#e1ebde",
      });
      shape(
        svg,
        "text",
        {
          x: cx,
          y: cy + 4,
          fill: active ? "white" : "#315643",
          "text-anchor": "middle",
          "font-size": 13,
        },
        "N" + a.id,
      );
    });
    const c = net.pending,
      ev = net.events.at(-1);
    $("growth").textContent =
      net.nodes.length +
      " permanent networks · " +
      (c
        ? "Candidate N" +
          c.node.id +
          " under review (" +
          c.count +
          "/6 new settings)"
        : ev
          ? "N" + ev.id + " " + ev.kind + " on trial " + ev.n
          : "Watching for repeated surprises");
    const links = $("links");
    links.replaceChildren();
    add(links, "h3", "Network activity");
    for (let e of net.nodes) {
      add(
        links,
        "div",
        "N" +
          e.id +
          " · " +
          e.uses +
          " activations · " +
          e.contradictions +
          " strong contradictions · recent surprise " +
          e.surprise.toFixed(3) +
          " · reliability " +
          pct(e.reliability),
        "line mini",
      );
      add(
        links,
        "div",
        Object.entries(e.links)
          .map(
            ([id, w]) =>
              "N" +
              id +
              " → N" +
              e.id +
              " " +
              ((0.42 / Math.max(1, ids.length - 1)) * Math.tanh(w)).toFixed(3),
          )
          .join("   /   "),
        "mini",
      );
    }
    for (let v of net.events.slice().reverse())
      add(
        links,
        "p",
        "Trial " +
          v.n +
          " · N" +
          v.id +
          " " +
          v.kind +
          (v.gain !== undefined
            ? " · log loss reduction " + v.gain.toFixed(4)
            : ""),
        "mini",
      );
  }
  function render() {
    $("answer").replaceChildren();
    const r = g.predict(x),
      last = log.at(-1);
    $("trial").textContent = "Trial " + (log.length + 1);
    $("bits").textContent = mask(x);
    $("count").textContent = log.length + " reports";
    $("question").textContent = m.q;
    $("outcome").textContent = "Chance of “" + m.yes + "”";
    $("forecast").textContent = pct(r.p);
    $("meter").style.width = pct(r.p);
    $("advice").textContent =
      advice || "Select any configuration or choose Suggest test.";
    $("inputs").replaceChildren();
    m.inputs.forEach((s, i) => {
      const b = add($("inputs"), "button", s);
      b.setAttribute("aria-pressed", !!W.bit(x, i));
      b.onclick = () => {
        x ^= 1 << i;
        advice = "You changed " + s + ".";
        pair = null;
        render();
        $("inputs").children[i].focus({ preventScroll: true });
      };
    });
    $("event").textContent = last
      ? "Trial " +
        log.length +
        " · " +
        mask(last.x) +
        " · predicted " +
        pct(last.p) +
        " for “" +
        m.yes +
        "”. " +
        last.source +
        " reported “" +
        (last.y ? m.yes : m.no) +
        "” (" +
        pct(last.trust) +
        " reliable)."
      : "No observations yet. Each experiment records the forecast, then teaches the networks.";
    chart();
    graph();
    const hyps = $("hypotheses");
    hyps.replaceChildren();
    if (!log.length) add(hyps, "p", "Awaiting first observation.", "mini");
    else
      for (const h of g.full.hypotheses().slice(0, 3)) {
        const row = add(hyps, "div", "", "flex line");
        add(row, "span", L.describe(L.rules[h.i], m.inputs));
        add(row, "strong", pct(h.weight));
      }
    const compare = $("compare");
    compare.replaceChildren();
    for (let i = 0; i < 3; i++) {
      const row = add(compare, "div", "", "flex line");
      add(
        row,
        "span",
        ["Single", "Two linked", "Growing graph"][i] + " · " + pct(r.probs[i]),
      );
      add(row, "small", pct(r.w[i]) + " share");
    }
    const k = +$("contrast").value,
      off = x & ~(1 << k),
      on = off | (1 << k);
    const a = g.predict(off).p,
      b = g.predict(on).p;
    const effect = $("effect");
    effect.replaceChildren();
    add(effect, "strong", "Off " + pct(a) + " → On " + pct(b));
    add(
      effect,
      "p",
      "Predicted change " + ((b - a) * 100).toFixed(1) + " percentage points.",
      "mini",
    );
    if (pair) add(effect, "div", pair, "line");
    const plan = g.full.plan(x);
    $("plan").textContent =
      "Growing graph suggests " +
      mask(plan.x) +
      " (" +
      pct(plan.p) +
      "), then " +
      mask(plan.y) +
      " (" +
      pct(plan.q) +
      ").";
    const hist = $("history");
    hist.replaceChildren();
    for (let i = log.length - 1; i >= Math.max(0, log.length - 80); i--) {
      const t = log[i];
      add(
        hist,
        "div",
        "#" +
          (i + 1) +
          " · " +
          mask(t.x) +
          " · " +
          pct(t.p) +
          " → " +
          (t.y ? m.yes : m.no) +
          " · " +
          t.source,
        "line",
      );
    }
    $("answer").replaceChildren();
    persist();
  }
  function space(n) {
    if (log.length + n <= 3000) return true;
    $("message").textContent =
      "Session limit reached. Export and reset this world to start again.";
    return false;
  }
  $("test").onclick = () => {
    if (!space(1)) return;
    train(x);
    advice = "The new forecast includes this observation.";
    pair = null;
    render();
  };
  $("auto").onclick = () => {
    if (!space(24)) return;
    for (let i = 0; i < 24; i++) {
      x = choose();
      train(x);
    }
    advice = "Ran 24 trials with " + $("policy").selectedOptions[0].text + ".";
    pair = null;
    render();
  };
  $("suggest").onclick = () => {
    x = choose();
    advice = "Proposed test. Run trial to see its outcome.";
    pair = null;
    render();
  };
  $("contrast").onchange = () => {
    pair = null;
    render();
  };
  $("pair").onclick = () => {
    if (!space(2)) return;
    if (world === 6 && log.length % 24 === 23) {
      $("message").textContent =
        "The mechanism changes after the next trial. Run one trial before comparing.";
      return;
    }
    $("message").textContent = "";
    const i = +$("contrast").value,
      a = x & ~(1 << i),
      b = a | (1 << i),
      u = g.predict(a).p,
      v = g.predict(b).p;
    const first = train(a),
      second = train(b);
    pair =
      "Before learning, " +
      pct(u) +
      " off and " +
      pct(v) +
      " on. Reports were “" +
      (first.y ? m.yes : m.no) +
      "” and “" +
      (second.y ? m.yes : m.no) +
      "”. Repeat to check noise.";
    render();
  };
  $("reset").onclick = () => {
    if (!log.length || confirm("Clear local learning in this world?"))
      openWorld(world, null);
  };
  W.meta.forEach((v, i) => (add($("world"), "option", v.name).value = i));
  $("world").onchange = () => load(+$("world").value);
  function save(name, blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  }
  $("save").onclick = () =>
    save(
      "SenseLab15-session.json",
      new Blob([JSON.stringify(snapshot())], { type: "application/json" }),
    );
  $("card").onclick = () => {
    const c = document.createElement("canvas");
    c.width = 600;
    c.height = 100;
    const ctx = c.getContext("2d");
    for (let i = 0; i < 6; i++) {
      ctx.fillStyle = W.bit(x, i) ? "#fff" : "#000";
      ctx.fillRect(100 * i, 0, 100, 100);
    }
    c.toBlob((blob) => save("controls.png", blob));
  };
  $("pulse").onclick = () => {
    const buf = new ArrayBuffer(44 + 12000),
      v = new DataView(buf);
    const str = (k, s) =>
      [...s].forEach((c, i) => v.setUint8(k + i, c.charCodeAt(0)));
    const u = (k, s) => v.setUint32(k, s, true),
      w = (k, s) => v.setUint16(k, s, true);
    str(0, "RIFF");
    u(4, 12036);
    str(8, "WAVEfmt ");
    u(16, 16);
    w(20, 1);
    w(22, 1);
    u(24, 8000);
    u(28, 16000);
    w(32, 2);
    w(34, 16);
    str(36, "data");
    u(40, 12000);
    for (let i = 0; i < 6000; i++)
      v.setInt16(
        44 + i * 2,
        (W.bit(x, Math.floor(i / 1000)) ? 7000 : 900) *
          Math.sin((i * Math.PI) / 4),
        true,
      );
    save("controls.wav", new Blob([buf], { type: "audio/wav" }));
  };
  $("inputfile").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      if (file.size > 500000)
        throw Error(
          "Only small sensor files or session exports are supported.",
        );
      if (file.name.toLowerCase().endsWith(".json")) {
        const data = JSON.parse(await file.text());
        if (!Number.isInteger(data.world) || !W.meta[data.world])
          throw Error("Unknown world.");
        if (confirm("Restore this session and replace its local world?"))
          openWorld(data.world, data);
        return;
      }
      let code = 0;
      if (file.type === "image/png") {
        const img = await createImageBitmap(file);
        if (img.width !== 600 || img.height !== 100)
          throw Error("Use a 600 × 100 control card.");
        const c = document.createElement("canvas");
        c.width = 6;
        c.height = 1;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0, 6, 1);
        img.close();
        const data = ctx.getImageData(0, 0, 6, 1).data;
        for (let i = 0; i < 6; i++) if (data[i * 4] > 127) code |= 1 << i;
      } else {
        const v = new DataView(await file.arrayBuffer());
        if (
          v.byteLength !== 12044 ||
          v.getUint32(0) !== 0x52494646 ||
          v.getUint32(24, true) !== 8000
        )
          throw Error("Use a WAV generated by this lab.");
        for (let i = 0; i < 6; i++) {
          let sum = 0;
          for (let j = 0; j < 1000; j++)
            sum += Math.abs(v.getInt16(44 + 2000 * i + 2 * j, true));
          if (sum / 1000 > 2000) code |= 1 << i;
        }
      }
      x = code;
      pair = null;
      advice = "Decoded " + mask(x) + " from the sensor file.";
      render();
    } catch (error) {
      $("message").textContent = error.message;
    } finally {
      e.target.value = "";
    }
  };
  if (location.hostname === "127.0.0.1" && location.protocol === "http:") {
    $("ask").hidden = false;
    $("lmNote").textContent =
      "MiniLM retrieves a fact from this experiment. FLAN-T5 generates an answer. Check it against the displayed evidence.";
    $("ask").onsubmit = async (e) => {
      e.preventDefault();
      const last = log.at(-1),
        h = g.full.hypotheses()[0];
      const facts = [
        [
          "What was the last reported result?",
          last ? (last.y ? m.yes : m.no) : "No trials yet",
        ],
        ["What is the predicted probability of success?", pct(g.predict(x).p)],
        [
          "What is the leading hypothesis?",
          last ? L.describe(L.rules[h.i], m.inputs) : "Unknown",
        ],
        [
          "How many networks are in the growing graph?",
          String(g.full.nodes.length),
        ],
        ["How many experiments have run?", String(log.length)],
        ["Which world is active?", m.name],
        [
          "What controls are selected?",
          m.inputs.filter((_, i) => W.bit(x, i)).join(", ") || "None",
        ],
      ];
      const requestedWorld = world,
        requestedX = x,
        requestedCount = log.length,
        requestedModel = g;
      const out = $("answer");
      out.textContent = "Generating locally…";
      try {
        const r = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ q: $("query").value, facts }),
        });
        const a = await r.json();
        if (!r.ok) throw Error(a.error);
        if (
          requestedWorld !== world ||
          requestedModel !== g ||
          requestedCount !== log.length ||
          x !== requestedX
        ) {
          out.textContent =
            "The experiment changed. Ask again to use current evidence.";
          return;
        }
        out.textContent = "Generated answer · " + a.answer;
        add(out, "p", "Retrieved evidence · " + a.evidence, "mini");
      } catch (err) {
        out.textContent = err.message;
      }
    };
  }
  load(1);
})();
