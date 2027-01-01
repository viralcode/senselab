(() => {
  const el = (id) => document.getElementById(id + "29");
  const meta = JSON.parse(el("model").textContent);
  const net = experienceWriter(meta);
  const compareTraining = outputAudit();
  let auditId = 0;
  function trainingMatch(code) {
    const out = el("overlap"),
      id = ++auditId;
    out.hidden = true;
    if (!code) return;
    compareTraining(code)
      .catch(() => "Training overlap unavailable in this browser.")
      .then((message) => {
        if (id !== auditId || el("code").value !== code) return;
        out.hidden = false;
        out.textContent = message;
      });
  }
  const slot = "senselab30." + meta.statistics.sha256;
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
    if (!Array.isArray(raw)) throw Error();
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
  const starter = JSON.parse(el("starter").textContent);
  function refresh() {
    el("loaded").textContent = "";
    el("load").disabled = starter.every((s) =>
      lessons.some((m) => m.prompt === s.prompt),
    );
    el("memory").textContent =
      lessons.length +
      " adapters · " +
      (ephemeral ? "session only" : "saved in this browser");
    el("saved").replaceChildren();
    lessons.forEach((m, i) => {
      const row = document.createElement("div");
      row.className = "line";
      const text = document.createElement("span");
      text.style.overflowWrap = "anywhere";
      text.textContent = m.prompt;
      const remove = document.createElement("button");
      remove.textContent = "Remove";
      remove.onclick = () => {
        lessons.splice(i, 1);
        save();
        reset();
      };
      row.append(text, remove);
      el("saved").append(row);
    });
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
  const algebra = programLibrary();
  const library = learnLibrary(net, algebra);
  net.library = library;
  net.discover = (rows) => {
    const scalar = synthesize(rows);
    if (scalar) return { code: scalar, origin: "Arithmetic synthesis" };
    const pipeline = algebra.discover(rows, library.skills());
    return (
      pipeline && { ...pipeline, probes: algebra.crossChecks(pipeline.path) }
    );
  };
  let db = null,
    lastCheck = null;
  const ready = openExperienceDB()
    .then(async (handle) => {
      const items = await handle("getAll");
      for (const item of items) library.accept(item);
      db = handle;
    })
    .catch(() => {})
    .then(() => displayLibrary());
  function displayLibrary() {
    el("libraryCount").textContent =
      library.records.size +
      " solutions · " +
      library.skills().length +
      " reusable chains · " +
      (db ? "saved locally" : "session only");
    el("library").replaceChildren();
    for (const r of [...library.records.values()].sort(
      (a, b) => b.updated - a.updated,
    )) {
      const line = document.createElement("div"),
        name = document.createElement("span"),
        use = document.createElement("button"),
        remove = document.createElement("button");
      line.className = "line";
      name.textContent =
        r.prompt +
        " · " +
        r.passed +
        " tests" +
        (r.path ? " · " + r.path.join(" → ") : "");
      use.textContent = "Recall";
      use.onclick = () => {
        el("mode").value = "auto";
        el("request").value = r.prompt;
        el("request").oninput();
        el("write").onclick();
      };
      remove.textContent = "Forget";
      remove.onclick = async () => {
        try {
          if (db) await db("delete", r.prompt);
          library.records.delete(r.prompt);
          displayLibrary();
          reset();
        } catch {
          msg("info", "Could not remove that saved solution.", "warn");
        }
      };
      line.append(name, use, remove);
      el("library").append(line);
    }
  }
  async function remember() {
    const check = lastCheck;
    if (!checked || !draft || !check || check.code !== el("code").value) return;
    await ready;
    if (lastCheck !== check) return;
    try {
      const record = library.save(draft.q, check.code, check.path, check.count);
      if (db)
        try {
          await db("put", record);
        } catch {
          db = null;
        }
      displayLibrary();
      if (lastCheck === check)
        el("saveNote").textContent = db
          ? "Learned and saved locally."
          : "Learned for this session only.";
    } catch (e) {
      if (lastCheck === check) el("saveNote").textContent = e.message;
    }
  }
  el("remember").onclick = remember;
  function download(name, content) {
    const link = document.createElement("a");
    link.download = name;
    link.href = URL.createObjectURL(
      new Blob([content], { type: "text/plain" }),
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  function displayControls(isFunction, path) {
    el("savePanel").hidden = el("exports").hidden = !isFunction;
    el("js").hidden = !path;
  }
  for (const id of ["py", "class", "cli", "js"])
    el(id).onclick = () => {
      try {
        if (id === "js") {
          if (!draft?.path || el("code").value !== algebra.emit(draft.path))
            throw Error(
              "Regenerate the original pipeline to export JavaScript.",
            );
          download("senselab.js", algebra.emit(draft.path, "js"));
        } else
          download(
            "senselab" + (id === "py" ? "" : "-" + id) + ".py",
            standalone(el("code").value, id),
          );
      } catch (e) {
        msg("info", e.message, "warn");
      }
    };
  fileTools(
    net,
    el,
    download,
    (q, code) => {
      reset();
      currentPrompt = q;
      el("request").value = q;
      draft = { q, code, desktop: true };
      for (const id of ["functionInputs", "fix", "lesson", "test"])
        el(id).hidden = true;
      el("download").hidden = false;
      displayControls(false);
      show(
        code,
        "Local source · API wrapper",
        "Review this draft before importing the selected module in your own Python environment.",
      );
    },
    meta.standard,
  );
  function msg(id, s, cls = "") {
    el(id).textContent = s;
    el(id).className = "msg " + cls;
  }
  function disableLearn() {
    checked = false;
    lastCheck = null;
    el("retry").hidden = el("ambiguity").hidden = true;
    el("patch").disabled = el("remember").disabled = true;
    el("saveNote").textContent = "";
    el("learn").disabled = true;
    msg("learned", "");
    msg("result", "");
    rev++;
  }
  function reset() {
    disableLearn();
    trainingMatch(null);
    el("answer").hidden = true;
    msg("info", "");
    draft = null;
  }
  function checkDraft(code) {
    msg(
      "info",
      incompleteDraft(code)
        ? "This draft has unmatched brackets or quotes. Review and edit the code before running it."
        : "",
      "warn",
    );
  }
  function show(code, origin, trace) {
    trainingMatch(origin.startsWith("Neural translation") ? code : null);
    checkDraft(code);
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
  // Keep manual test inputs attached to their request, never to the next prompt.
  const testFields = ["args", "want", "extra", "hold"];
  const previousTests = new Map();
  let currentPrompt = el("request").value.trim();
  el("request").oninput = () => {
    if (draft)
      previousTests.set(
        currentPrompt,
        testFields.map((id) => el(id).value),
      );
    reset();
    currentPrompt = el("request").value.trim();
    const values = previousTests.get(currentPrompt) || ["[]", "", "", ""];
    testFields.forEach((id, i) => (el(id).value = values[i]));
  };
  el("mode").onchange = reset;
  el("hold").oninput = el("extra").oninput = disableLearn;
  el("args").oninput = el("want").oninput = disableLearn;
  el("code").oninput = () => {
    trainingMatch(null);
    checkDraft(el("code").value);
    disableLearn();
    el("js").hidden = true;
    el("origin").textContent = "Edited draft";
    el("trace").textContent = draft?.range
      ? draft.range.trace
      : draft?.desktop
        ? "Save your edited script and review it before running it with desktop Python."
        : "Run the edited code to check your change.";
  };
  function install(additions) {
    const next = lessons.concat(additions);
    for (const old of lessons) {
      if (
        firstDraft(net, old.prompt, next)?.code !==
        firstDraft(net, old.prompt, lessons)?.code
      )
        throw Error("That update changed an earlier answer. Rolled back.");
    }
    lessons = next;
    save();
  }
  el("load").onclick = () => {
    try {
      const additions = starter.filter(
        (s) => !lessons.some((m) => m.prompt === s.prompt),
      );
      install(additions.map((s) => ({ ...s, delta: unpack(s.delta) })));
      reset();
      msg(
        "loaded",
        "Added " +
          additions.length +
          " local lesson(s). Choose Transfer and Write Python.",
      );
    } catch (e) {
      msg("loaded", e.message, "warn");
    }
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
      "Filtered rank",
      "Second largest distinct entry if the original value is even and divisible by 45",
      "[[360,360,315,180,90,0,-90]]",
      "180",
    ],
    [
      "Odd squares",
      "Sum the squares of positive odd numbers",
      "[[-3,0,2,3,5]]",
      "34",
    ],
    [
      "2D search",
      "create a search for a 2d array",
      "[[[1,2],[3,4]],3]",
      "[1,0]",
    ],
    [
      "Compose steps",
      "keep positive numbers then square each number then sum the list",
      "[[-3,2,4,0]]",
      "20",
    ],
    [
      "Reason about order",
      "sum the list after squaring each number after keep positive numbers",
      "[[-3,2,4,0]]",
      "20",
    ],
    [
      "Transfer",
      "multiply each value by 3 then keep the first three elements then sum the list",
      "[[2,-1,4,9]]",
      "15",
    ],
    ["Open website", "write a program that opens google", "[]", ""],
    [
      "Bounded loop",
      "write a loop that terminates at 10, loop should print 1 - 10",
      "[]",
      "",
    ],
    ["Print text", "write a program to print hello world", "[]", ""],
    [
      "Word counts",
      "count word frequencies ignoring case",
      '["Fall rain fall"]',
      '{"fall":2,"rain":1}',
    ],
    [
      "Nested lists",
      "flatten nested lists recursively",
      "[[[1],2,[[3]]]]",
      "[1,2,3]",
    ],
    [
      "Distinct rank",
      "Find the second largest unique number without sorting",
      "[[9,9,4,7,7,-1]]",
      "7",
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
      el("hold").value = "";
      el("mode").value = ["Filtered rank", "Odd squares"].includes(label)
        ? "translate"
        : "auto";
      el("extra").value =
        label === "Transfer"
          ? "[[[1,2]],9]\n[[[]],0]"
          : ["Compose steps", "Reason about order"].includes(label)
            ? "[[[-1,3]],9]\n[[[]],0]"
            : "";
      currentPrompt = q;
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
  el("write").onclick = () => writeDraft();
  function writeDraft(fromChat = null) {
    reset();
    const q = el("request").value.trim();
    if (!q) return msg("info", "Describe a Python function first.", "warn");
    const mode = el("mode").value;
    const r =
      fromChat ||
      (mode === "blank"
        ? {
            code: "def solve(data):\n    return data\n",
            blank: true,
            length: 0,
            lessons: 0,
          }
        : mode === "translate"
          ? net.translate(q)
          : mode === "byte"
            ? net.byteDraft(q, true)
            : firstDraft(net, q, lessons));
    if (r?.reason) return msg("info", r.reason, "warn");
    if (!r)
      return msg(
        "info",
        "No complete draft. Try a shorter description with a specific input and output.",
        "warn",
      );
    draft = {
      q,
      code: r.code,
      path: r.path,
      literal: !!r.literal,
      desktop: !!r.desktop,
      range: r.spec ? r : null,
      selection:
        r.selection ||
        (!r.execution &&
        !r.blank &&
        !r.literal &&
        !r.desktop &&
        !r.spec &&
        r.recalled
          ? net.selectionRules?.parse(q)
          : null),
      noSort:
        mode !== "translate" && !r.literal && net.selectionRules?.noSort(q),
    };
    displayControls(
      !draft.literal && !draft.desktop && !draft.range,
      draft.path,
    );
    el("fix").textContent = r.spec ? "Repair loop" : "Try other drafts & edits";
    for (const id of ["functionInputs", "fix", "lesson"])
      el(id).hidden = draft.literal || draft.desktop;
    if (mode === "translate") el("fix").hidden = el("lesson").hidden = true;
    el("test").hidden = draft.desktop;
    el("download").hidden = !draft.desktop;
    if (r.spec) {
      el("functionInputs").hidden = el("lesson").hidden = true;
      el("download").hidden = false;
      el("test").textContent = "Check output";
      show(r.code, "Bounded loop", r.trace);
      if (!fromChat) checkRange(true);
      return;
    }
    if (draft.desktop) {
      show(
        r.code,
        "Desktop Python · " + r.api,
        "Review the script and run it with Python 3 on your computer. Studio cannot run desktop APIs. Nothing has been launched.",
      );
      return;
    }
    el("test").textContent = draft.literal ? "Run Python" : "Run test";
    if (draft.literal) {
      show(
        r.code,
        "Neural copy",
        "The writer selected text from your request. Check the message before running.",
      );
      return;
    }
    if (draft.selection && !draft.selection.reason) {
      const rules = net.selectionRules;
      const [example, ...crossChecks] = rules.examples(draft.selection);
      draft.rankChecks = crossChecks;
      if (
        el("args").value.trim() === "[]" &&
        ["want", "extra", "hold"].every((k) => !el(k).value.trim())
      ) {
        el("args").value = JSON.stringify(example.args);
        el("want").value = JSON.stringify(example.want);
      }
      show(
        r.code,
        r.recalled
          ? "Verified library"
          : r.translated
            ? "Neural translation · rule-based checks"
            : r.byte
              ? "Rule-assisted rank · byte decoder"
              : "Local correction",
        rules.trace(draft.selection) + " · Run test to check edge cases.",
      );
      return;
    }
    if (r.translated) {
      show(
        r.code,
        mode === "translate"
          ? "Neural translation · raw"
          : "Neural translation",
        r.trace,
      );
      return;
    }
    show(
      r.code,
      r.blank
        ? "Your function"
        : r.recalled
          ? "Verified library"
          : r.execution
            ? "Recurrent plan"
            : r.byte
              ? "Legacy byte decoder"
              : r.semantic
                ? "Semantic draft"
                : r.steps
                  ? "Composed neural steps"
                  : r.adapted
                    ? "Neural instruction draft"
                    : "Neural draft",
      r.blank
        ? "Edit the function and test it with expected results."
        : r.recalled
          ? (r.exact ? "Exact" : "Similar") +
            " saved prompt · " +
            r.recalled +
            " · run fresh tests"
          : (r.steps
              ? r.steps + " steps"
              : r.length + (r.byte ? " bytes" : " tokens")) +
            " · " +
            r.lessons +
            " active lessons · no tests used" +
            (r.execution
              ? " · Execution order — " + r.execution.join(" → ")
              : ""),
    );
  }
  function tests() {
    const args = JSON.parse(el("args").value);
    if (!Array.isArray(args)) throw Error("Arguments must be a JSON array.");
    const want = el("want").value.trim();
    const rows = [{ args, want: want ? JSON.parse(want) : undefined }];
    const extra = el("extra").value.trim();
    if (extra) {
      if (!want)
        throw Error("Enter the first expected output before adding tests.");
      for (const line of extra.split(/\n+/)) {
        const pair = JSON.parse(line);
        if (
          !Array.isArray(pair) ||
          pair.length !== 2 ||
          !Array.isArray(pair[0])
        )
          throw Error(
            "Each additional test needs [arguments, expected output].",
          );
        rows.push({ args: pair[0], want: pair[1] });
      }
    }
    if (rows.length > 5) throw Error("Use at most five examples.");
    return rows;
  }
  el("download").onclick = () => {
    if (!draft?.desktop && !draft?.range) return;
    const link = document.createElement("a");
    link.download = "senselab.py";
    link.href = URL.createObjectURL(
      new Blob([el("code").value], { type: "text/plain" }),
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  let queue = Promise.resolve();
  function checkRange(repair) {
    const r = draft.range,
      original = el("code").value;
    disableLearn();
    const id = rev;
    msg("result", "Checking printed output in offline Python…");
    queue = queue
      .then(async () => {
        if (id !== rev) return;
        const candidates = repair
          ? rangeCandidates(r, original)
          : [[{ code: wrapRange(original), source: original }]].values();
        const stdout = r.stdout ? r.stdout + "\n" : "";
        const result = await window.check30(
          candidates,
          [{ args: [], stdout }],
          repair,
        );
        if (id !== rev) return;
        if (result.error || result.index < 0)
          throw Error(
            result.error || "No candidate matched the required output.",
          );
        if (result.candidate.source !== original)
          show(result.candidate.source, "Repaired loop", r.trace);
        msg(
          "result",
          (result.count > 1 ? "Repaired and checked" : "Checked") +
            " against the extracted constraints\n" +
            (result.log || "(no output)"),
          "good",
        );
      })
      .catch((e) => {
        if (id === rev) msg("result", e.message, "warn");
      });
    return queue;
  }
  const samples = [
    [
      "numbers",
      "Square a number and add three",
      [
        [[-2], 7],
        [[0], 3],
        [[1], 4],
        [[4], 19],
        [[7], 52],
      ],
    ],
    [
      "chain",
      "Sort distinct magnitudes",
      [
        [[[2, -3, 4, 2]], [2, 3, 4]],
        [[[1, 2, 3]], [1, 2, 3]],
        [[[-4, 3, -3, 0]], [0, 3, 4]],
        [[[-9, 7, -7, 0, 1]], [0, 1, 7, 9]],
      ],
    ],
    [
      "strings",
      "Make lowercase slugs",
      [
        [["Here is TEST"], "here-is-test"],
        [["A B c"], "a-b-c"],
        [["my   Name IS"], "my-name-is"],
        [[" Clean  THIS "], "clean-this"],
      ],
    ],
  ];
  for (const [id, name, input] of samples)
    el(id).onclick = () => {
      reset();
      el("sampleName").value = name;
      el("samples").value = input.map((v) => JSON.stringify(v)).join("\n");
    };
  el("samples").oninput = el("sampleName").oninput = reset;
  function parsePair(line) {
    const pair = JSON.parse(line);
    if (!Array.isArray(pair) || pair.length !== 2 || !Array.isArray(pair[0]))
      throw Error("Each line needs [arguments, result].");
    return { args: pair[0], want: pair[1] };
  }
  function clarify(rows, result) {
    const alternative = result.path
      ? algebra.discover(rows, library.skills(), 4, 4500, result.path)
      : contrastSynthesis(rows);
    if (!alternative || alternative.code !== result.code) return;
    const args = alternative.args;
    el("question").textContent =
      "Two programs fit your examples but disagree on " +
      JSON.stringify(args) +
      ". Which result should this input produce?";
    el("clarify").value = "";
    el("ambiguity").hidden = false;
    el("confirm").onclick = async () => {
      try {
        const want = JSON.parse(el("clarify").value);
        el("hold").value = JSON.stringify([args, want]);
        await run(false);
      } catch {
        msg("result", "Enter a valid JSON result.", "warn");
      }
    };
  }
  el("synthesize").onclick = async () => {
    reset();
    try {
      const description = el("sampleName").value.trim();
      if (!description)
        throw Error("Describe your examples so you can reuse the result.");
      const lines = el("samples")
        .value.trim()
        .split(/\n+/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (lines.length < 3 || lines.length > 5)
        throw Error("Use three to five examples.");
      const hold = lines.length > 3 ? lines.pop() : "";
      const rows = lines.map(parsePair);
      if (hold) parsePair(hold);
      const generation = rev;
      await ready;
      if (rev !== generation) return;
      const result = net.discover(rows);
      if (!result)
        throw Error(
          "No matching program within the search budget. Use small integers, flat lists or ASCII text.",
        );
      const { code, path } = result;
      currentPrompt = description;
      el("request").value = currentPrompt;
      el("mode").value = "auto";
      el("args").value = JSON.stringify(rows[0].args);
      el("want").value = JSON.stringify(rows[0].want);
      el("extra").value = lines.slice(1).join("\n");
      el("hold").value = hold;
      draft = { q: currentPrompt, code, path };
      for (const k of ["functionInputs", "test", "fix"]) el(k).hidden = false;
      el("download").hidden = el("lesson").hidden = true;
      el("fix").textContent = "Try other drafts & edits";
      el("test").textContent = "Run test";
      displayControls(true, path);
      show(
        code,
        result.origin,
        path
          ? path.join(" → ") +
              " · " +
              result.attempts +
              " expansions · " +
              result.units +
              " search steps"
          : "Expression inferred from examples. Check additional inputs.",
      );
      const originalDraft = draft;
      await run(false);
      if (!hold && draft === originalDraft && checked) clarify(rows, result);
    } catch (e) {
      msg("info", e.message, "warn");
    }
  };
  el("retry").onclick = async () => {
    if (!draft || !el("hold").value.trim()) return;
    el("extra").value = [el("extra").value.trim(), el("hold").value.trim()]
      .filter(Boolean)
      .join("\n");
    el("hold").value = "";
    await run(true);
  };
  async function run(repair) {
    if (draft?.range) return checkRange(repair);
    if (!draft || draft.desktop) return;
    disableLearn();
    const id = rev;
    el("test").disabled = el("fix").disabled = true;
    try {
      const script = draft.literal;
      const rows = script ? [{ args: [] }] : tests();
      let start = el("code").value;
      if (script) {
        const parsed = quotedPrint(start);
        if (!parsed || !/^print\s*\(/.test(start.trim()))
          throw Error("Use a single print statement with one quoted string.");
        start = "def solve():\n    " + parsed.code;
      }
      if (repair && rows[0].want === undefined)
        throw Error("Enter an expected output to compare alternatives.");
      const holdout =
        !script && el("hold").value.trim() ? parsePair(el("hold").value) : null;
      if (
        holdout &&
        rows.some(
          (r) => JSON.stringify(r.args) === JSON.stringify(holdout.args),
        )
      )
        throw Error("Use an independent input that the search has not seen.");
      const path =
        draft.path && start === algebra.emit(draft.path) ? draft.path : null;
      const current = { path, probes: path ? algebra.crossChecks(path) : [] };
      const batches = repair
        ? searchDrafts(net, draft.q, lessons, start, revisions, rows, current)
        : [[{ code: start, origin: "Current draft", ...current }]].values();
      msg(
        "result",
        repair
          ? "Checking drafts against all examples…"
          : "Starting local Python…",
      );
      const rankChecks = (draft.rankChecks || []).filter(
        (t) =>
          !holdout || JSON.stringify(holdout.args) !== JSON.stringify(t.args),
      );
      const r = await window.check30(batches, rows, repair, {
        holdout,
        noSort: draft.noSort,
        rankChecks,
      });
      if (id !== rev) return;
      if (r.error) throw Error(r.error);
      if (r.index < 0)
        throw Error(
          "No match among " + r.count + " candidates. The draft is unchanged.",
        );
      if (r.auditError) {
        el("retry").hidden =
          !r.independent || rows.length >= 5 || rows[0].want === undefined;
        msg(
          "result",
          r.auditError + " · This candidate was not learned.",
          "warn",
        );
        return;
      }
      if (r.count > 1) {
        draft.path = r.candidate.path;
        displayControls(true, draft.path);
        show(
          r.candidate.code,
          r.candidate.origin,
          r.count + " candidates checked · selected by tests",
        );
      }
      if (script) {
        msg("result", "Output\n" + r.log, "good");
        return;
      }
      checked = rows[0].want !== undefined;
      const summary =
        rows.length > 1
          ? rows.length + " tests passed · first result "
          : checked
            ? "Test passed · "
            : "Returned ";
      msg(
        "result",
        [
          r.log,
          summary + JSON.stringify(r.value),
          r.probes ? r.probes + " generated cross-checks passed" : "",
          rankChecks.length ? rankChecks.length + " rank checks passed" : "",
          draft.noSort ? "No sorted() or .sort() detected" : "",
          holdout ? "Independent check passed" : "",
        ]
          .filter(Boolean)
          .join("\n"),
        "good",
      );
      el("patch").disabled =
        el("remember").disabled =
        el("learn").disabled =
          !checked;
      if (checked) {
        lastCheck = {
          count: rows.length + Number(!!holdout),
          code: el("code").value,
          path: draft.path,
        };
        if (
          el("autoLearn").checked &&
          holdout &&
          new Set(rows.map((r) => JSON.stringify(r.args))).size >= 3
        )
          await remember();
      }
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
      if (firstDraft(net, q, lessons)?.code === code)
        throw Error(
          "The writer already reproduces that function. Edit it to teach a different behavior.",
        );
      const { m, losses } = net.teach(q, code, lessons);
      install([{ ...m, prompt: q }]);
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
  mountChat30(
    net,
    (q) => firstDraft(net, q, lessons),
    (q, result) => {
      if (
        draft &&
        el("code").value.trimEnd() !== draft.code.trimEnd() &&
        !confirm("Replace your edited Python draft with this chat draft?")
      )
        return false;
      el("mode").value = result.raw ? "translate" : "auto";
      el("request").value = q;
      el("request").oninput();
      writeDraft(result);
      return true;
    },
  );
})();
