(() => {
  const $ = (id) => document.getElementById(id);
  const titles = {
    general: "Python essentials",
    algos: "Algorithms",
    arrays: "Arrays",
    loops: "Loops",
    chains: "Transformations",
    practical: "Applications",
  };
  const samples = [
    ["While loop", "create a while loop"],
    ["Countdown", "Count down from 12 to 1 using a while loop"],
    ["Class", "Write a stack class"],
    ["Read CSV", "Write a function to read a CSV file"],
    ["2D search", "create a search for a 2d array"],
    ["Chain steps", "Keep even numbers then square them then sum them"],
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
    source = "";
    $("copy").textContent = "Copy";
    $("error").hidden = $("result").hidden = true;
  }
  function render(q, r) {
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
    if (r.worst < 0.58 || r.ranked[0].p < 0.62)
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
      "Check the logic before running this draft. The browser has not executed it.";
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
      "The routing network chose " +
      titles[r.name] +
      ". Four connected groups of neurons encoded the prompt. The decoder used this context and its previous tokens to predict each new token." +
      (r.changed ? " A second pass used a shorter version of the prompt." : "");
    $("result").hidden = false;
  }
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
      if (q === $("prompt").value.trim()) render(q, writer.generate(q));
    } catch (e) {
      $("error").textContent = e.message;
      $("error").hidden = false;
    } finally {
      busy = false;
      $("go").disabled = false;
      $("go").textContent = "Write Python →";
    }
  }
  $("go").onclick = run;
  $("prompt").oninput = reset;
  $("prompt").onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      run();
    }
  };
  for (const [title, q] of samples) {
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
  function fileText() {
    if ([titles.general, titles.algos].includes($("author").textContent)) {
      const heading =
        "# SenseLab 21. Potential training-source credits and licenses follow.\n";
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
