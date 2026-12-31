(() => {
  const $ = (id) => document.getElementById(id);
  const titles = {
    general: "Essentials",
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
    const terms = r.terms.filter((w) => !ignore.has(w));
    const misses = Array.from(
      new Set(terms.filter((w) => !r.known.includes(w))),
    );
    const total = terms.filter((w) => r.known.includes(w)).length;
    if (
      !terms.length ||
      !total ||
      !r.source.trim() ||
      (r.worst < 0.4 && r.fit > 0.2)
    )
      throw Error(
        "SenseLab could not identify the task. Try naming a Python operation and its input.",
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
      (warns.length && (!r.syntax || r.worst < 0.58 || misses.length > 0)
        ? " warn"
        : "");
    $("author").textContent = titles[r.name];
    $("syntax").className = r.syntax ? "" : "bad";
    $("syntax").textContent = r.syntax ? "Syntax check passed" : "Check syntax";
    $("meta").textContent = r.trace.length + " token predictions · Local";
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
      "SenseLab used " +
      titles[r.name] +
      ". " +
      (r.clauses
        ? "The writer decoded " +
          r.clauses +
          " instruction segments in sequence. "
        : "") +
      "Four connected groups of neurons encoded the prompt. The decoder used this context and its previous tokens to predict each new token." +
      (r.changed ? " An additional pass revised the first draft." : "");
    $("result").hidden = false;
  }
  let revision = 0;
  function resetTest() {
    revision++;
    $("out").textContent = "";
    $("test").disabled = false;
    $("test").textContent = "Run example";
  }
  function populate(q) {
    resetTest();
    const found = samples.find((rec) => rec[1] === q);
    const signature = source.match(/^def (\w+\([^)]*\))/m);
    $("fields").hidden = !signature;
    $("args").value = found?.[2] ?? "";
    $("expected").value = found?.[3] ?? "";
    $("exampleHelp").textContent = signature
      ? "Enter positional arguments for " +
        signature[1] +
        ". An expected result lets SenseLab test alternate drafts."
      : "Run this script and see what it prints.";
    $("test").textContent = signature ? "Run example" : "Run script";
  }
  $("args").oninput = $("expected").oninput = resetTest;
  $("test").onclick = async () => {
    const rev = ++revision;
    const out = $("out");
    out.className = "";
    try {
      const fn = !$("fields").hidden;
      const args = fn ? JSON.parse($("args").value.trim() || "[]") : [];
      if (!Array.isArray(args))
        throw Error(
          "Use a JSON array of arguments. For one list, try [[1, 2, 3]].",
        );
      const checking = fn && !!$("expected").value.trim();
      const expected = checking ? JSON.parse($("expected").value) : null;
      const q = $("prompt").value.trim();
      $("test").disabled = true;
      out.textContent = "Running in a temporary Python worker…";
      const first = await runLocal(source, args);
      if (rev !== revision) return;
      let tries = 1;
      let answer = first;
      if (
        checking &&
        !mathMode &&
        (first.error || !sameValue(first.value, expected))
      ) {
        out.textContent = "Trying alternative predictions…";
        for (const r of writer.candidates(q)) {
          if (tries >= 8 || rev !== revision) break;
          if (
            !r.source.match(/^def /m) ||
            r.source === source ||
            !r.syntax ||
            r.worst < 0.2
          )
            continue;
          tries++;
          const alt = await runLocal(r.source, args);
          if (rev !== revision) return;
          if (!alt.error && sameValue(alt.value, expected)) {
            try {
              render(q, r);
            } catch {
              continue;
            }
            $("exampleHelp").textContent =
              "An alternate draft matched this example. Try another input before relying on it.";
            answer = alt;
            break;
          }
        }
      }
      if (rev !== revision) return;
      const passed =
        checking && !answer.error && sameValue(answer.value, expected);
      const summary =
        answer.error ||
        (answer.script
          ? answer.value || "No printed output"
          : (answer.log ? answer.log + "\n" : "") +
            "Returned " +
            JSON.stringify(answer.value));
      out.className = answer.error || (checking && !passed) ? "bad" : "";
      out.textContent =
        (checking
          ? (passed ? "Example passed" : "No match") +
            " · " +
            tries +
            (tries === 1 ? " draft" : " drafts") +
            "\n"
          : "") + summary;
      if (!answer.error && !$("notice").classList.contains("warn"))
        $("notice").textContent =
          "Ran locally in MicroPython. Check the result on other inputs.";
    } catch (e) {
      if (rev === revision) {
        out.className = "bad";
        out.textContent =
          e instanceof SyntaxError
            ? "Use valid JSON, with double quotes around strings."
            : e.message;
      }
    } finally {
      if (rev === revision) $("test").disabled = false;
    }
  };
  async function run() {
    if (busy || !writer) return;
    reset();
    busy = true;
    $("go").disabled = true;
    $("go").textContent = "Writing…";
    const q = $("prompt").value.trim();
    try {
      if (!q) throw Error("Please enter a Python request.");
      await new Promise((r) => setTimeout(r, 20));
      if (q !== $("prompt").value.trim()) return;
      if (mathMode) {
        learnFromRows(q);
        return;
      }
      {
        render(q, writer.generate(q));
        populate(q);
      }
    } catch (e) {
      $("error").textContent = e.message;
      $("error").hidden = false;
    } finally {
      busy = false;
      $("go").disabled = false;
      $("go").textContent = mathMode ? "Find formula →" : "Write Python →";
    }
  }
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
      : "Describe a task or link steps with “then”. Run a small example to check the result.";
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
        "# SenseLab 22. Potential training-source credits and licenses follow.\n";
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
