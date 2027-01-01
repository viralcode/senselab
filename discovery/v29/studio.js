(() => {
  const el = (id) => document.getElementById(id + "29");
  const meta = JSON.parse(el("model").textContent);
  const net = experienceWriter(meta);
  const slot = "senselab29." + meta.statistics.sha256;
  const encode = (v) => {
    const bytes = new Uint8Array(v.buffer);
    let s = "";
    for (let i = 0; i < bytes.length; i += 16384)
      s += String.fromCharCode(...bytes.subarray(i, i + 16384));
    return btoa(s);
  };
  const unpack = (s) =>
    new Float32Array(Uint8Array.from(atob(s), (x) => x.charCodeAt(0)).buffer);
  let lessons = [],
    ephemeral = false,
    rev = 0,
    draft = null,
    checked = false;
  try {
    const raw = JSON.parse(localStorage.getItem(slot) || "[]");
    if (raw.length > 8) throw Error();
    lessons = raw.map((r) => {
      const delta = unpack(r.delta);
      if (
        !Number.isFinite(r.norm) ||
        delta.length !== meta.tokens.length * 80 ||
        r.center.length !== 160 ||
        typeof r.prompt !== "string" ||
        !delta.every(Number.isFinite) ||
        !r.center.every(Number.isFinite)
      )
        throw Error();
      return { ...r, delta };
    });
  } catch {
    ephemeral = true;
  }
  function refresh() {
    el("memory").textContent =
      lessons.length +
      " / 8 lessons · " +
      (ephemeral ? "session only" : "saved in this browser");
    el("undo").disabled = el("clear").disabled = !lessons.length;
  }
  function save() {
    try {
      if (lessons.length)
        localStorage.setItem(
          slot,
          JSON.stringify(
            lessons.map((m) => ({ ...m, delta: encode(m.delta) })),
          ),
        );
      else localStorage.removeItem(slot);
      ephemeral = false;
    } catch {
      ephemeral = true;
    }
    refresh();
  }
  function msg(id, s, cls = "") {
    el(id).textContent = s;
    el(id).className = "msg " + cls;
  }
  function disableLearn() {
    checked = false;
    el("learn").disabled = true;
    msg("learned", "");
    msg("result", "");
    rev++;
  }
  function reset() {
    disableLearn();
    el("answer").hidden = true;
    msg("info", "");
    draft = null;
  }
  function show(code, origin, trace) {
    disableLearn();
    el("answer").hidden = false;
    el("origin").textContent = origin;
    el("code").value = code;
    el("code").rows = Math.max(
      4,
      Math.min(12, code.trim().split("\n").length + 1),
    );
    el("trace").textContent = trace;
  }
  el("request").oninput = reset;
  el("args").oninput = el("want").oninput = disableLearn;
  el("code").oninput = () => {
    disableLearn();
    el("origin").textContent = "Edited draft";
    el("trace").textContent = "Run the edited function to check your change.";
  };
  el("undo").onclick = () => {
    lessons.pop();
    save();
    reset();
  };
  el("clear").onclick = () => {
    lessons = [];
    save();
    reset();
  };
  refresh();
  const examples = [
    ["Column sort", el("request").value, el("args").value, el("want").value],
    [
      "2D search",
      "create a search for a 2d array",
      "[[[1,2],[3,4]],3]",
      "[1,0]",
    ],
    ["While loop", "create a while loop", "[5]", ""],
    ["Reverse text", "reverse a string", '["SenseLab"]', '"baLesneS"'],
    [
      "Custom score",
      "calculate the score for a list of numbers",
      "[[3,4,5]]",
      "14",
    ],
  ];
  for (const [label, q, x, y] of examples) {
    const button = document.createElement("button");
    button.textContent = label;
    button.onclick = () => {
      reset();
      el("request").value = q;
      el("args").value = x;
      el("want").value = y;
      if (label === "Custom score")
        msg(
          "info",
          "Try a new scoring rule. Add two to the sum of the numbers. Generate a draft, edit it and run the test.",
        );
    };
    el("examples").append(button);
  }
  el("write").onclick = () => {
    reset();
    const q = el("request").value.trim();
    if (!q) return msg("info", "Describe a Python function first.", "warn");
    const r = net.decode(q, 1, lessons)[0];
    if (!r)
      return msg(
        "info",
        "No complete draft. Try a shorter description with a specific input and output.",
        "warn",
      );
    draft = { q, code: r.code };
    show(
      r.code,
      "Neural draft",
      r.length + " tokens · " + r.lessons + " active lessons · no tests used",
    );
  };
  function tests() {
    const args = JSON.parse(el("args").value);
    if (!Array.isArray(args)) throw Error("Arguments must be a JSON array.");
    const want = el("want").value.trim();
    return { args, want: want ? JSON.parse(want) : undefined };
  }
  function same(a, b) {
    if (a === b) return true;
    return (
      !!a &&
      !!b &&
      typeof a === "object" &&
      typeof b === "object" &&
      Array.isArray(a) === Array.isArray(b) &&
      Object.keys(a).length === Object.keys(b).length &&
      Object.keys(a).every((k) => Object.hasOwn(b, k) && same(a[k], b[k]))
    );
  }
  async function run(repair) {
    disableLearn();
    const id = rev;
    el("test").disabled = el("fix").disabled = true;
    try {
      const { args, want } = tests();
      if (repair && want === undefined)
        throw Error("Enter an expected output to compare alternatives.");
      const start = el("code").value;
      const attempts = [[start, "Current draft"]];
      if (repair) {
        for (const r of net.decode(draft.q, 4, lessons))
          attempts.push([r.code, "Alternate neural draft"]);
        for (const c of revisions(start)) attempts.push([c, "Rule-based edit"]);
      }
      const seen = new Set();
      const candidates = attempts.filter(([code]) => {
        if (seen.has(code)) return false;
        seen.add(code);
        return true;
      });
      msg(
        "result",
        repair
          ? "Checking up to " +
              candidates.length +
              " candidates in local Python…"
          : "Starting local Python…",
      );
      const r = repair
        ? await window.try29(
            candidates.map((c) => c[0]),
            args,
            want,
          )
        : await window.run29(start, args);
      if (id !== rev) return;
      if (r.error) throw Error(r.error);
      if (repair && r.index < 0)
        throw Error(
          "No match among " +
            candidates.length +
            " candidates. The displayed draft is unchanged.",
        );
      if (want !== undefined && !same(r.value, want))
        throw Error(
          "Returned " +
            JSON.stringify(r.value) +
            " · expected " +
            JSON.stringify(want),
        );
      if (repair && r.index > 0) {
        const [code, origin] = candidates[r.index];
        show(
          code,
          origin,
          "Selected by the example · " + (r.index + 1) + " candidates checked",
        );
      }
      msg(
        "result",
        [
          r.log,
          want === undefined
            ? "Returned " + JSON.stringify(r.value)
            : "Test passed · " + JSON.stringify(r.value),
        ]
          .filter(Boolean)
          .join("\n"),
        "good",
      );
      checked = want !== undefined;
      el("learn").disabled = !checked;
    } catch (e) {
      if (id === rev)
        msg(
          "result",
          e instanceof SyntaxError
            ? "Use valid JSON for arguments and expected output."
            : e.message,
          "warn",
        );
    } finally {
      el("test").disabled = el("fix").disabled = false;
    }
  }
  el("test").onclick = () => run(false);
  el("fix").onclick = () => run(true);
  el("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(el("code").value);
      el("copy").textContent = "Copied";
    } catch {
      el("copy").textContent = "Select text to copy";
    }
    setTimeout(() => (el("copy").textContent = "Copy Python"), 1500);
  };
  el("learn").onclick = () => {
    if (!checked || !draft) return;
    el("learn").disabled = true;
    try {
      const code = el("code").value.trimEnd() + "\n";
      const q = draft.q;
      if (net.decode(q, 1, lessons)[0]?.code === code)
        throw Error(
          "The writer already reproduces that function. Edit it to teach a different behavior.",
        );
      const { m, losses } = net.teach(q, code, lessons);
      const next = lessons.concat({ ...m, prompt: q });
      for (const old of lessons) {
        if (
          net.decode(old.prompt, 1, next)[0]?.code !==
          net.decode(old.prompt, 1, lessons)[0]?.code
        )
          throw Error("That update changed an earlier answer. Rolled back.");
      }
      lessons = next;
      save();
      msg(
        "learned",
        "Learned in " +
          losses.length +
          " passes. Training loss " +
          losses[0].toFixed(3) +
          " → " +
          losses.at(-1).toFixed(3) +
          ". Select Write Python again to check the prediction.",
        "good",
      );
    } catch (e) {
      msg("learned", e.message, "warn");
    }
  };
})();
