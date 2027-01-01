(() => {
  const $ = (id) => document.getElementById(id);
  let transformer,
    arityModel,
    verified = null,
    activeModel = "";
  const forceConnected = () => $("engine").value === "connected";
  //__POLICY__
  //__WORKFLOWS__
  const titles = {
    workflow: "Workflow Transformer · 25M",
    connected: "Connected Transformer",
    general: "Essentials",
    reduce: "Collections",
    skills: "Python tools",
    steps: "Multi-step",
    tasks: "Python tasks",
    algos: "Algorithms",
    arrays: "Arrays",
    loops: "Loops",
    chains: "Transformations",
    practical: "Applications",
  };
  const samples = [
    [
      "25M · Sales totals",
      "Copy the numbers then keep numbers above 11 then multiply each by 3 then take the first 2 entries then sum the results",
      "[[5,12,15,40]]",
      "81",
    ],
    [
      "25M · Clean words",
      "Trim each word then keep strings containing e then uppercase the strings then sort ascending then join with spaces",
      '[[" tree ", "blue", "sky"]]',
      '"BLUE TREE"',
    ],
    [
      "25M · Row sums",
      "Sum each row then keep numbers at least 8 then square each number then sort descending then return the list",
      "[[[4,5],[2],[3,10]]]",
      "[169,81]",
    ],
    [
      "Signed filter",
      "Keep values > -5 then square them then sum them",
      "[[-7, -5, -4, 0, 3]]",
      "25",
    ],
    ["Compare", "Return a <= b", "[4, 4]", "true"],
    ["Negative loop", "Print numbers from -3 to 3 using a while loop"],
    [
      "Sum of cubes",
      "Find the sum of cubes of even numbers in a list",
      "[[2, 3, 4]]",
      "72",
    ],
    ["Remove vowels", "Remove vowels from a string", '["SenseLab"]', '"SnsLb"'],
    [
      "Five steps",
      "Keep numbers above 17 then multiply by 3 then remove duplicates then sort descending then take first 4",
      "[[4, 32, 23, 15, 23, 18, 52, 19]]",
      "[156,96,69,57]",
    ],
    [
      "Clean text",
      "Split by commas then strip each string then remove empty strings then lowercase each word then remove duplicates then sort",
      '["Sky, Rain, , SKY, Sun"]',
      '[ "rain", "sky", "sun" ]',
    ],
    [
      "Filter & sum",
      "Keep multiples of 7 then cube them then sum them",
      "[[2, 7, 14, 18]]",
      "3087",
    ],
    ["While loop", "create a while loop"],
    ["Countdown", "Count down from 12 to 1 using a while loop"],
    ["Class", "Write a stack class"],
    ["Read CSV", "Write a function to read a CSV file"],
    [
      "2D search",
      "create a search for a 2d array",
      "[[[1, 2], [4, 9]], 9]",
      "[1, 1]",
    ],
    [
      "Chain steps",
      "Keep even numbers then square them then sum them",
      "[[1,2,3,4]]",
      "20",
    ],
    ["API", "Create a REST API"],
    [
      "Algorithm",
      "Write a function to compute the edit distance between two words",
    ],
  ];
  $("prompt").value = samples[0][1];
  let writer,
    source = "",
    busy = false;
  function paint(text) {
    const code = $("code");
    code.replaceChildren();
    for (let piece of text.match(/\b\w+\b|[^\w]+/g) || []) {
      const span = document.createElement("span");
      span.textContent = piece;
      if (
        /^(def|for|in|if|return|None|False|True|else|while|from|import|class|not|and|or|elif|break|continue|as|with|yield|raise|async|await|pass|try|except)$/.test(
          piece,
        )
      )
        span.className = "key";
      if (/^\d+$/.test(piece)) span.className = "number";
      if (
        /^(range|enumerate|append|len|zip|sorted|int|str|print|sum|input|open)$/.test(
          piece,
        )
      )
        span.className = "fun";
      code.append(span);
    }
    if (code.textContent !== text) code.textContent = text;
  }
  //__MEMORY__
  function reset() {
    resetTest();
    source = "";
    $("copy").textContent = "Copy";
    $("error").hidden = $("result").hidden = true;
  }
  function render(q, r) {
    $("traceKey").hidden = false;
    const warns = [];
    const ignore = new Set(
      "a i am to how do would can the could you please create write show me something program function make code get of for in example python an that and a some with using give simple use want my".split(
        " ",
      ),
    );
    const terms = (r.terms || []).filter((w) => !ignore.has(w));
    const misses = Array.from(
      new Set(terms.filter((w) => !r.known.includes(w))),
    );
    const total = terms.filter((w) => r.known.includes(w)).length;
    if (
      r.name !== "workflow" &&
      (!terms.length ||
        !total ||
        !r.source.trim() ||
        (r.worst < 0.4 && r.fit > 0.2))
    )
      throw Error(
        "SenseLab could not identify the task. Try naming a Python operation and its input.",
      );
    if (r.name === "workflow")
      warns.push(
        "Check the order of the steps and try more inputs. The model can miss changes in wording.",
      );
    if (r.name === "connected")
      warns.push(
        "Experimental local Transformer. Verify each operation and test new inputs.",
      );
    if (r.weak)
      warns.push(
        "Weak match. Verify the operation and return type with examples.",
      );
    if (r.readRetry)
      warns.push(
        "A shorter read request replaced a draft that would write a file. Check the returned data format.",
      );
    if (
      /\b(javascript|typescript|react|java|html|ruby|golang|swift|kotlin|rust|php)\b/i.test(
        q,
      ) &&
      !/\bpython\b/i.test(q)
    )
      throw Error(
        "This version writes Python only. Try describing the Python task you need.",
      );
    if (!r.syntax)
      warns.push(
        "This draft may be incomplete or invalid. Check the syntax before running it.",
      );
    if (r.unbound) warns.push("A numeric bound is missing.");
    if (misses.length && misses.length >= terms.length * 0.3)
      warns.push(
        "The model may have missed “" + misses.slice(0, 4).join("”, “") + "”.",
      );
    if (r.worst < 0.58 || (!r.clauses && r.ranked[0].p < 0.62))
      warns.push(
        "The model was uncertain. Check the output against your request.",
      );
    if (
      (/\bwhile\b/i.test(q) && !/\bwhile\b/.test(r.source)) ||
      (/\bfor loop\b/i.test(q) && !/\bfor\b/.test(r.source))
    )
      warns.push("The draft may use a different kind of loop.");
    if (/-\d|\d+\.\d+/.test(q) && r.name === "loops")
      warns.push("Loop bounds work best with nonnegative integers.");
    if (r.name === "loops" && !/\d/.test(q))
      warns.push(
        "No bounds were given. Check the example range and stopping condition.",
      );
    if (r.name === "practical" && /^from |^import /m.test(r.source))
      warns.push("Check whether the imported packages are installed.");
    $("notice").textContent =
      warns.join(" ") ||
      "Check the logic before running this draft. Use the local runner for a small test.";
    $("notice").className =
      "small" +
      (warns.length &&
      (r.weak || !r.syntax || r.worst < 0.58 || misses.length > 0)
        ? " warn"
        : "");
    activeModel = r.name;
    $("author").textContent = titles[r.name];
    $("syntax").className = r.syntax ? "" : "bad";
    $("syntax").textContent = r.syntax ? "Syntax check passed" : "Check syntax";
    $("meta").textContent =
      r.trace.length +
      " tokens · " +
      r.reviewed +
      (r.reviewed === 1 ? " draft" : " drafts");
    source = r.source;
    paint(source);
    $("pieces").replaceChildren();
    for (const p of r.trace) {
      const s = document.createElement("span");
      s.textContent = p.tok.replaceAll("\n", "↵").replaceAll(" ", "·");
      s.title = (100 * p.p).toFixed(2) + "% token probability";
      if (p.copy) s.className = "number";
      $("pieces").append(s);
    }
    $("explanation").textContent =
      "A learned reviewer compared the prompt to generated code. It ranked " +
      r.reviewed +
      " distinct draft(s). SenseLab used " +
      titles[r.name] +
      ". " +
      (r.clauses
        ? "The writer decoded " +
          r.clauses +
          " instruction segments in sequence. "
        : "") +
      "Four connected groups of neurons encoded the prompt. The decoder used this context and its previous tokens to predict each new token." +
      (r.changed ? " An additional pass revised the first draft." : "");
    if (r.name === "connected") {
      $("explanation").textContent =
        "The local SenseLab 24 Transformer generated these Python tokens. Three causal attention layers use four interacting experts each. Input normalization preserved signs and replaced numbers with copy slots. The model saw “" +
        r.prompt +
        "”." +
        (r.feedback
          ? " It also received the failed comparison and your test result."
          : "");
    }
    if (r.name === "workflow") {
      $("explanation").textContent =
        "The 25.1M-parameter SenseLab Transformer decoded " +
        r.clauses +
        " steps, including the function header, assignments and return. Each step starts with its own attention cache. Green tokens copy numbers or characters from your request.";
    }
    $("result").hidden = false;
  }
  let revision = 0;
  const extra = $("extra");
  function resetTest() {
    $("memoryNote").textContent = "";
    verified = null;
    $("remember").disabled = true;
    revision++;
    $("out").textContent = "";
    $("test").disabled = false;
    $("addCase").hidden = $("fields").hidden || extra.childElementCount >= 4;
    $("optional").hidden = !!extra.childElementCount;
    $("test").textContent = $("fields").hidden
      ? "Run script"
      : extra.childElementCount
        ? "Run tests"
        : "Run example";
  }
  function addCase(args = "", expected = "") {
    if (extra.childElementCount >= 4) return;
    const row = $("caseTemplate").content.cloneNode(true);
    const [x, y] = row.querySelectorAll("input");
    x.value = args;
    y.value = expected;
    row.querySelector("button").onclick = () => {
      x.closest(".case").remove();
      resetTest();
    };
    extra.append(row);
    resetTest();
    if (!args) x.focus();
  }
  $("addCase").onclick = () => addCase();
  function populate(q) {
    extra.replaceChildren();
    const found = samples.find((rec) => rec[1] === q);
    const signature = source.match(/^def (\w+\([^)]*\))/m);
    $("fields").hidden = !signature;
    $("args").value = found?.[2] ?? "";
    $("expected").value = found?.[3] ?? "";
    if (signature && found?.[0] === "Sum of cubes") {
      addCase("[[-2, 1, 6]]", "208");
      addCase("[[]]", "0");
    }
    if (signature && found?.[0] === "Signed filter") {
      addCase("[[-5, -6, 2]]", "4");
      addCase("[[]]", "0");
    }
    $("exampleHelp").textContent = signature
      ? "Enter positional arguments for " +
        signature[1] +
        ". For multiple tests, provide every expected result."
      : "Run this script and see what it prints.";
    resetTest();
  }
  $("args").oninput = $("expected").oninput = extra.oninput = resetTest;
  function readCases() {
    if ($("fields").hidden) return [{ args: [] }];
    const rows = [$("fields"), ...extra.children];
    return rows.map((row, i) => {
      const [x, y] = row.querySelectorAll("input");
      const target = y.value.trim();
      if (!target && rows.length > 1)
        throw Error("Test " + (i + 1) + " needs an expected result.");
      try {
        const args = JSON.parse(x.value.trim() || "[]");
        if (!Array.isArray(args))
          throw Error(
            "Use a JSON array of arguments. For one list, try [[1, 2, 3]].",
          );
        return { args, expected: target ? JSON.parse(target) : undefined };
      } catch (e) {
        throw Error(
          "Test " +
            (i + 1) +
            ": " +
            (e instanceof SyntaxError
              ? "Use valid JSON, with double quotes around strings."
              : e.message),
        );
      }
    });
  }
  async function checkCases(code, cases, rev, stopOnFailure = false) {
    const results = [];
    for (const { args, expected } of cases) {
      const result = await runLocal(code, args);
      if (rev !== revision) return [];
      const ok =
        !result.error &&
        (expected === undefined || sameValue(result.value, expected));
      results.push({ ...result, ok, expected });
      if (!ok && stopOnFailure) break;
    }
    return results;
  }
  function describe(result) {
    if (result.error) return result.error;
    if (result.script) return result.value || "No printed output";
    return (
      (result.log ? result.log + "\n" : "") +
      "Returned " +
      JSON.stringify(result.value) +
      (result.ok ? "" : " · expected " + JSON.stringify(result.expected))
    );
  }
  $("test").onclick = async () => {
    const rev = ++revision;
    const out = $("out");
    out.className = "";
    try {
      const cases = readCases();
      const checking = cases[0].expected !== undefined;
      const q = $("prompt").value.trim();
      $("test").disabled = true;
      out.textContent = "Running in a temporary Python worker…";
      let results = await checkCases(source, cases, rev);
      if (rev !== revision) return;
      let tries = 1;
      if (
        checking &&
        !mathMode &&
        activeModel !== "workflow" &&
        results.some((r) => !r.ok)
      ) {
        out.textContent = "Testing alternate drafts against your examples…";
        const deadline = performance.now() + 10000;
        for (const r of alternatives(q, cases, results)) {
          if (tries >= 8 || rev !== revision || performance.now() > deadline)
            break;
          if (
            !/^def /m.test(r.source) ||
            r.source === source ||
            !compatible(r.source) ||
            !r.syntax ||
            r.worst < 0.2 ||
            r.sim < 0.24
          )
            continue;
          tries++;
          const alt = await checkCases(r.source, cases, rev, true);
          if (rev !== revision) return;
          if (alt.length === cases.length && alt.every((a) => a.ok)) {
            try {
              render(q, r);
            } catch {
              continue;
            }
            $("copy").textContent = "Copy";
            $("exampleHelp").textContent =
              "An alternate draft matched all supplied examples. Check it on new inputs.";
            results = alt;
            break;
          }
        }
      }
      if (rev !== revision) return;
      const passed = results.filter((r) => r.ok).length;
      const good = passed === cases.length;
      if (good && checking) {
        verified = cases;
        $("remember").disabled = false;
      }
      const many = cases.length > 1;
      const label =
        (good ? "" : "No match") +
        (many
          ? (good ? "" : " · ") + passed + "/" + cases.length + " tests passed"
          : good
            ? "Example passed"
            : "");
      out.className = good ? "" : "bad";
      out.textContent =
        (checking
          ? label + " · " + tries + (tries === 1 ? " draft" : " drafts") + "\n"
          : "") +
        results
          .map(
            (r, i) =>
              (many ? i + 1 + (r.ok ? " ✓ " : " ✗ ") : "") + describe(r),
          )
          .join("\n");
    } catch (e) {
      if (rev === revision) {
        out.className = "bad";
        out.textContent = e.message;
      }
    } finally {
      if (rev === revision) $("test").disabled = false;
    }
  };
  function compatible(code) {
    if (!$("arity").value) return true;
    const signature = /^def \w+\(([^)]*)\)/m.exec(code);
    if (!signature) return false;
    const parts = signature[1].trim() ? signature[1].split(",") : [];
    const wanted = Number($("arity").value);
    return (
      !signature[1].includes("*") &&
      wanted >= parts.filter((p) => !p.includes("=")).length &&
      wanted <= parts.length
    );
  }
  function rankedDrafts(q) {
    const candidates = draftsFor(q);
    const preferred = experiences.get(memoryId(q))?.model;
    if (preferred)
      candidates.sort(
        (a, b) => Number(b.name === preferred) - Number(a.name === preferred),
      );
    const allowed = candidates.filter((r) => compatible(r.source));
    if (
      !allowed.length &&
      $("arity").value &&
      !forceConnected() &&
      !requestRoute(q).required
    ) {
      allowed.push(...writer.candidates(q).filter((r) => compatible(r.source)));
    }
    if (!allowed.length)
      throw Error(
        "No prediction matched the requested argument count. Clarify the parameters.",
      );
    return allowed;
  }
  async function run() {
    if (busy || !writer) return;
    reset();
    busy = true;
    $("engine").disabled = $("arity").disabled = true;
    $("go").disabled = true;
    $("go").textContent = "Writing…";
    const q = $("prompt").value.trim();
    try {
      if (!q) throw Error("Please enter a Python request.");
      await new Promise((r) => setTimeout(r, 20));
      if (q !== $("prompt").value.trim()) return;
      if (mathMode) {
        activeModel = "formula";
        learnFromRows(q);
        restore(q);
        return;
      }
      const workflow = $("engine").value === "workflow";
      const automatic =
        $("engine").value === "auto" && q.split(/\bthen\b|;|\n+/i).length >= 4;
      let drafts;
      if (workflow || automatic) {
        try {
          drafts = [await writeWorkflow(q)];
        } catch (err) {
          if (workflow) throw err;
        }
      }
      if (!drafts) drafts = rankedDrafts(q);
      const checked = await pythonJob({ drafts: drafts.map((r) => r.source) });
      if (q !== $("prompt").value.trim()) return;
      if (checked.error) throw Error(checked.error);
      const primary = drafts.find(
        (r, i) =>
          checked.valid[i] &&
          (r.name === "workflow" || (r.worst > 0.09 && r.sim >= 0.24)),
      );
      if (!primary)
        throw Error(
          "No draft met both syntax and prompt-match checks. Try describing one Python operation with its input and expected output.",
        );
      render(q, primary);
      populate(q);
      restore(q);
    } catch (e) {
      $("error").textContent = e.message;
      $("error").hidden = false;
    } finally {
      busy = false;
      $("engine").disabled = $("arity").disabled = false;
      $("go").disabled = false;
      $("go").textContent = mathMode ? "Find formula →" : "Write Python →";
    }
  }
  $("engine").onchange = $("arity").onchange = reset;
  $("go").onclick = run;
  $("prompt").oninput = reset;
  $("prompt").onkeydown = (e) => {
    if (
      e.key === "Enter" &&
      !e.shiftKey &&
      !e.isComposing &&
      (!mathMode || e.ctrlKey || e.metaKey)
    ) {
      e.preventDefault();
      run();
    }
  };
  const phrases = [
    [
      "Two inputs",
      "2, 3 -> 11\n4, 5 -> 29\n-1, 3 -> -1\n7, 2 -> 23\n0, 8 -> 8",
    ],
    ["One input", "3 -> 10\n4 -> 17\n7 -> 50\n10 -> 101"],
    [
      "Three inputs",
      "5, 2, 1 -> 11\n4, 3, 5 -> 17\n8, 1, 6 -> 14\n-4, 6, 2 -> -22\n10, 4, 7 -> 47",
    ],
  ];
  let mathMode = false;
  const drafts = [$("prompt").value, phrases[0][1]];
  function switchMode(isMath) {
    if (busy) return;
    drafts[+mathMode] = $("prompt").value;
    mathMode = isMath;
    $("settings").hidden = isMath;
    $("prompt").value = drafts[+isMath];
    $("prompt").rows = isMath ? 5 : 3;
    $("prompt").placeholder = isMath
      ? "1, 2 -> 3"
      : "Describe a short Python task";
    $("prompt").setAttribute(
      "aria-label",
      isMath ? "Number examples" : "Coding question",
    );
    $("intro").textContent = isMath
      ? "Give 3 to 16 examples using whole numbers. SenseLab searches for a short arithmetic formula that fits every row."
      : "Try a 25M workflow or ask for a short function. Use “then” between steps and test the result below.";
    $("inputLabel").textContent = isMath ? "INPUTS → OUTPUT" : "YOUR REQUEST";
    $("hint").textContent = isMath
      ? "New line per example · Ctrl + Enter to solve"
      : "Enter to write · Shift + Enter for a new line";
    $("go").textContent = isMath ? "Find formula →" : "Write Python →";
    $("words").setAttribute("aria-pressed", String(!isMath));
    $("nums").setAttribute("aria-pressed", String(isMath));
    $("examples").replaceChildren();
    for (const [title, q] of isMath ? phrases : samples) {
      const b = document.createElement("button");
      b.textContent = title;
      b.onclick = () => {
        if (!busy) {
          if (!mathMode && title.startsWith("25M"))
            $("engine").value = "workflow";
          else if (!mathMode && $("engine").value === "workflow")
            $("engine").value = "auto";
          $("prompt").value = q;
          run();
        }
      };
      $("examples").append(b);
    }
    reset();
  }
  $("words").onclick = () => switchMode(false);
  $("nums").onclick = () => switchMode(true);
  switchMode(false);
  function learnFromRows(q) {
    const rows = parseExamples(q),
      r = synthesize(rows, writer.guide);
    if (!r)
      throw Error(
        "No match within the search limit. Check your examples or try a simpler arithmetic rule.",
      );
    source = r.source;
    paint(source);
    $("author").textContent = "Formula";
    $("syntax").textContent = "Fits " + rows.length + " examples";
    $("syntax").className = "";
    $("meta").textContent = r.tried.toLocaleString() + " combinations tried";
    $("notice").className = "small";
    $("notice").textContent =
      "Several rules may fit. Try an input that was not in your examples.";
    $("explanation").textContent =
      "A trained neural network ranked operators using all the examples. A bounded search combined them and compared each expression with your outputs. The system prints the matching expression inside a Python function. Operator scores are shown below.";
    $("pieces").replaceChildren();
    for (const { op, p } of r.priority) {
      const tag = document.createElement("span");
      tag.textContent = op + " " + Math.round(100 * p) + "%";
      $("pieces").append(tag);
    }
    $("traceKey").hidden = true;
    $("result").hidden = false;
    populate(q);
    $("args").value = JSON.stringify(rows[0][0]);
    $("expected").value = JSON.stringify(rows[0][1]);
  }
  function fileText() {
    if (
      [titles.general, titles.algos, titles.tasks].includes(
        $("author").textContent,
      )
    ) {
      const heading =
        "# SenseLab 24. Potential training-source credits and licenses follow.\n";
      return (
        source +
        "\n" +
        heading +
        $("credits")
          .textContent.split("Attribution 4.0 International")[0]
          .split("\n")
          .map((line) => "# " + line)
          .join("\n") +
        "\n"
      );
    }
    return source;
  }
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(fileText());
      $("copy").textContent = "Copied";
    } catch {
      let r = document.createRange();
      r.selectNodeContents($("code"));
      let s = window.getSelection();
      s.removeAllRanges();
      s.addRange(r);
      $("copy").textContent = "Use system copy";
    }
  };
  $("save").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([fileText()], { type: "text/plain;charset=utf-8" }),
    );
    a.download = "senselab.py";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  };
  async function init() {
    const data = Uint8Array.from(atob($("modeldata").textContent), (c) =>
      c.charCodeAt(0),
    );
    $("modeldata").remove();
    const bin = await new Response(
      new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).arrayBuffer();
    arityModel = JSON.parse($("arityModel").textContent);
    $("arityModel").remove();
    transformer = createTransformer(JSON.parse($("sl24").textContent));
    $("sl24").remove();
    loadMemory();
    writer = loadNetworks(new Uint8Array(bin), globalThis.senseSyntax);
    $("status").textContent = "Local models ready";
    $("go").disabled = false;
  }
  init().catch(() => {
    $("status").textContent = "Offline models unavailable";
    $("error").textContent =
      "Save the file and open it in a recent browser with JavaScript enabled.";
    $("error").hidden = false;
  });
})();
