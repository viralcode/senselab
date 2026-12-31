(() => {
  const $ = (id) => document.getElementById(id);
  const el = (parent, tag, text = "", cls = "") => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    e.textContent = text;
    parent.append(e);
    return e;
  };
  const btn = (parent, label, fn) => {
    const b = el(parent, "button", label);
    b.type = "button";
    b.onclick = fn;
    return b;
  };
  const examples = {
    discover: [
      [
        "Best running sum",
        "[2,-5,0,-2,-3,-1,3] → 3\n[4,-5,4,1] → 5\n[-2,-3,-4,1,-1,-5,2,1] → 3\n[-1,5,4,-4] → 9\n[-2,4,-4,-4,1,-5,0,0] → 4\n[4,0,-5,-1,1] → 4\n[2,-1,4,4] → 9\n[1,-1,-4,1] → 1",
      ],
      [
        "Positive streak",
        "[2,-5,0,-2,-3,-1,3] → 1\n[4,-5,4,1] → 2\n[-2,-3,-4,1,-1,-5,2,1] → 2\n[-1,5,4,-4] → 2\n[-2,4,-4,-4,1,-5,0,0] → 1\n[4,0,-5,-1,1] → 1\n[2,-1,4,4] → 2\n[1,-1,-4,1] → 1",
      ],
      [
        "Total movement",
        "[2,-5,0,-2,-3,-1,3] → 23\n[4,-5,4,1] → 25\n[-2,-3,-4,1,-1,-5,2,1] → 23\n[-1,5,4,-4] → 16\n[-2,4,-4,-4,1,-5,0,0] → 32\n[4,0,-5,-1,1] → 19\n[2,-1,4,4] → 10\n[1,-1,-4,1] → 11",
      ],
      [
        "Trailing positives",
        "[2,-5,0,-2,-3,-1,3] → 3\n[4,-5,4,1] → 5\n[-2,-3,-4,1,-1,-5,2,1] → 3\n[-1,5,4,-4] → 0\n[-2,4,-4,-4,1,-5,0,0] → 0\n[4,0,-5,-1,1] → 1\n[2,-1,4,4] → 8\n[1,-1,-4,1] → 1",
      ],
      [
        "Weighted sum",
        "[2,-5,0,-2,-3,-1,3] → -16\n[4,-5,4,1] → 10\n[-2,-3,-4,1,-1,-5,2,1] → -29\n[-1,5,4,-4] → 5\n[-2,4,-4,-4,1,-5,0,0] → -47\n[4,0,-5,-1,1] → -10\n[2,-1,4,4] → 28\n[1,-1,-4,1] → -9",
      ],
    ],
    math: [
      ["Long multiplication", "7843 × 296"],
      ["Linear equation", "3(x + 4) = 39"],
      ["Fractions", "2/3 + 1/6"],
      ["Word problem", "A box contains 8 pens. How many pens in 13 boxes?"],
      ["Percentages", "What is 15% of 260?"],
    ],
    code: [
      ["Binary search", "Write a Python function for binary search"],
      ["Fibonacci", "Generate a list of Fibonacci numbers"],
      ["Combine functions", "Keep even numbers then square them then sum them"],
      ["Reverse text", "Reverse a string"],
      ["Two sum", "Find the indices of two numbers that add up to a target"],
    ],
  };
  let solver,
    memory,
    mode = "",
    lab,
    ticket = 0;
  function select(next) {
    if (mode === "discover") memory = $("q").value;
    ticket++;
    mode = next;
    for (const key of ["discover", "math", "code"])
      $(key).setAttribute("aria-pressed", String(next === key));
    const math = next === "math",
      disc = next === "discover";
    $("heading").textContent = disc
      ? "Discover a rule"
      : math
        ? "Solve a problem"
        : "Write Python";
    $("q").classList.toggle("loops", disc);
    $("q").rows = disc ? 8 : 2;
    $("q").maxLength = disc ? 2400 : 400;
    $("guide").hidden = !disc;
    $("intro").textContent = math
      ? "Solve an expression, a linear equation or a short word problem."
      : "Ask for a function or join list operations with “then”.";
    $("q").value = "";
    $("q").placeholder = math
      ? "Try 3(x + 4) = 39"
      : "Try “remove duplicates then sort descending”";
    $("hint").textContent = math
      ? "Press Enter to solve"
      : "Python 3.10+ · Text only";
    $("go").textContent = math ? "Solve →" : "Write Python →";
    $("pick").hidden = math;
    $("typeNote").hidden = !math;
    if (disc) {
      $("pick").hidden = true;
      $("intro").textContent =
        "Show SenseLab what a function should do. It will search for a Python loop that fits your examples.";
      $("q").value = memory ?? examples.discover[0][1];
      $("q").placeholder = "[1, 3, -2] → 4";
      $("hint").textContent = "2 to 16 lists · Use → or =";
      $("go").textContent = "Find a rule →";
    }
    $("pick").selectedIndex = 0;
    $("examples").replaceChildren();
    $("result").replaceChildren();
    for (let [label, q] of examples[next])
      btn($("examples"), label, () => {
        $("q").value = q;
        $("pick").selectedIndex = 0;
        submit();
      });
  }
  function details(container, title) {
    const det = el(container, "details");
    el(det, "summary", title);
    return det;
  }
  function mathView(box, o) {
    el(
      box,
      "div",
      o.solved ? "Solution" : o.story ? "Proposed answer" : "Result",
      "tag",
    );
    el(box, "div", o.answer, "answer");
    if (o.decimal) el(box, "div", "≈ " + o.decimal, "muted");
    if (o.story)
      el(
        box,
        "div",
        o.story.label +
          (o.story.resolved ? " (word order checked)" : "") +
          " · " +
          o.expr +
          "  Check that this is the calculation you meant.",
        "sub",
      );
    if (o.steps.length) {
      el(box, "h3", "Calculation");
      for (let s of o.steps) el(box, "div", s, "mathline");
    }
    const n = o.log.count;
    if (n) {
      el(
        box,
        "div",
        n.toLocaleString() +
          " neural column prediction" +
          (n === 1 ? "" : "s") +
          " · Integer results checked exactly.",
        "sub",
      );
      const det = details(
        box,
        n > 10 ? "First 10 column predictions" : "Column predictions",
      );
      el(
        det,
        "p",
        "Digits are read right to left. Multiplication also uses addition to combine partial products. In and out represent the carry or borrow.",
        "muted",
      );
      const tbl = el(det, "table"),
        head = el(tbl, "tr");
      for (const s of ["Operation", "In", "Digit", "Out"]) el(head, "th", s);
      for (const t of o.log.trace) {
        const row = el(tbl, "tr");
        for (const s of [
          t.a + " " + ["+", "−", "×"][t.op] + " " + t.b,
          t.carry,
          t.digit,
          t.next,
        ])
          el(row, "td", String(s));
      }
    } else
      el(
        box,
        "div",
        o.story
          ? "The network selected the expression. Exact rules computed the result."
          : "This expression used the exact solver only.",
        "sub",
      );
  }
  function highlighted(parent, source) {
    const pre = el(parent, "pre", "", "code");
    for (let token of source.match(
      /'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|\b\w+\b|[^\w'"]+|./gs,
    ) || []) {
      const cls = /^['"]/.test(token)
        ? "str"
        : /^(def|and|or|not|in|if|elif|else|while|for|return|import|from|lambda|as|raise|True|False|None|is)$/.test(
              token,
            )
          ? "kw"
          : /^\d+$/.test(token)
            ? "num"
            : /^(sum|sorted|int|str|range|enumerate|list|dict|len|zip|set|abs|print)$/.test(
                  token,
                )
              ? "fn"
              : "";
      if (cls) el(pre, "span", token, cls);
      else pre.append(document.createTextNode(token));
    }
    if (pre.textContent !== source) pre.textContent = source;
  }
  function credits(plans) {
    const lines = ["# SenseLab 19 | Adapted Python examples"];
    for (const { lesson: r } of plans)
      if (r.url)
        lines.push(
          "# " +
            r.source +
            " · " +
            (r.source === "Keon" ? "MIT" : "CC BY 4.0") +
            " · " +
            r.url,
        );
    if (plans.some((p) => p.lesson.source === "Keon"))
      lines.push(
        ...document
          .querySelector(".license")
          .textContent.split("\n")
          .map((s) => "# " + s),
      );
    if (plans.some((p) => p.lesson.source === "30 seconds of code"))
      lines.push(
        "# https://creativecommons.org/licenses/by/4.0/ · Reformatted and adapted",
      );
    return lines.join("\n") + "\n\n";
  }
  async function codeView(box, o) {
    el(
      box,
      "div",
      o.plans.length === 1 ? "Python function" : "Composed Python program",
      "tag",
    );
    const chain = el(box, "div", "", "chain");
    for (const plan of o.plans) {
      if (chain.childElementCount) el(chain, "span", "→");
      el(chain, "span", plan.lesson.title, "chip");
    }
    const file =
      credits(o.plans) +
      o.source +
      '\nif __name__ == "__main__":\n    print(' +
      o.example +
      ")\n";
    highlighted(box, o.source);
    el(box, "h3", "Example call");
    highlighted(box, "print(" + o.example + ")");
    const buttons = el(box, "div", "", "row");
    btn(buttons, "Copy Python", async (e) => {
      const b = e.currentTarget;
      try {
        await navigator.clipboard.writeText(file);
        b.textContent = "Copied";
      } catch {
        const area = el(box, "textarea");
        area.value = file;
        area.readOnly = true;
        area.select();
        b.textContent = "Select and copy below";
      }
    });
    btn(buttons, "Save .py", () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(
        new Blob([file], { type: "text/plain;charset=utf-8" }),
      );
      a.download =
        (o.plans.length > 1 ? "transform" : o.plans[0].lesson.name) + ".py";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    });
    const note = el(
      box,
      "div",
      "Generated locally. Review before running.",
      "sub",
    );
    const d = details(box, "How this code was produced");
    el(
      d,
      "p",
      "The network recalls individual lessons token by token. A compiler writes the connecting function when you choose multiple steps. Neighbor signals were learned during training.",
      "muted",
    );
    for (const p of o.plans) {
      el(d, "h3", p.lesson.title);
      el(
        d,
        "div",
        p.score === null
          ? "Selected from library"
          : "Prompt matched by neural router",
        "muted",
      );
      el(d, "div", "Linked lessons · " + p.neighbors.join(", "), "muted");
      if (p.lesson.url) {
        const a = el(d, "a", "Adapted from " + p.lesson.source + " ↗");
        a.href = p.lesson.url;
        a.target = "_blank";
        a.rel = "noopener";
      } else el(d, "small", "SenseLab original");
    }
    if (globalThis.crypto?.subtle) {
      for (const p of o.plans) {
        const bytes = new Uint8Array(
          await crypto.subtle.digest(
            "SHA-256",
            new TextEncoder().encode(p.code),
          ),
        );
        const hex = Array.from(bytes, (b) =>
          b.toString(16).padStart(2, "0"),
        ).join("");
        if (hex !== p.lesson.sha256)
          throw Error(
            "Generated text differs from its tested lesson. Output withheld.",
          );
      }
      note.textContent =
        (o.plans.length > 1
          ? "Each function matches its trained example. The composition is new."
          : "This function matches its trained example.") +
        " The page does not run Python.";
    }
  }
  async function submit() {
    if (!lab) return;
    const n = ++ticket,
      q = $("q").value.trim(),
      key = $("pick").value;
    $("result").replaceChildren();
    $("go").disabled = true;
    const box = el($("result"), "section", "", "card");
    try {
      if (!q) throw Error("Type a question or choose an example above.");
      el(box, "p", "Running locally…");
      await new Promise((r) => setTimeout(r, 18));
      if (n !== ticket) return;
      box.replaceChildren();
      if (mode === "discover")
        discoveryPanel({
          box,
          rows: solver.parse(q),
          solver,
          el,
          btn,
          highlighted,
          details,
          submit,
          guided: $("guide").value === "network",
        });
      else if (mode === "math") mathView(box, lab.math(q));
      else await codeView(box, lab.code(q, key));
    } catch (e) {
      box.classList.add("error");
      box.replaceChildren();
      el(box, "h2", "Try a different prompt");
      el(box, "div", e.message);
    } finally {
      if (
        n === ticket &&
        box.isConnected &&
        box.getBoundingClientRect().top > innerHeight * 0.5
      )
        box.scrollIntoView({ block: "start" });
      $("go").disabled = false;
    }
  }
  async function init() {
    const pack = $("weights"),
      s = atob(pack.textContent.trim());
    pack.remove();
    const v = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) v[i] = s.charCodeAt(i);
    const data = await new Response(
      new Blob([v]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).json();
    lab = createLab(data);
    solver = discovery(data.guide, loopGrammar());
    $("guide").onchange = () => submit();
    el($("pick"), "option", "Browse 85 functions").value = "";
    for (const item of [...lab.lessons].sort((a, b) =>
      a.title.localeCompare(b.title),
    ))
      el($("pick"), "option", item.title).value = item.key;
    $("pick").onchange = () => {
      if ($("pick").value) {
        $("q").value = $("pick").selectedOptions[0].textContent;
        submit();
      } else $("q").value = "";
    };
    $("q").oninput = () => {
      $("pick").selectedIndex = 0;
      if (mode === "discover") $("result").replaceChildren();
    };
    for (let key of ["discover", "math", "code"])
      $(key).onclick = () => select(key);
    $("form").onsubmit = (e) => {
      e.preventDefault();
      submit();
    };
    $("q").onkeydown = (e) => {
      if (
        e.key === "Enter" &&
        (mode !== "discover" || e.ctrlKey || e.metaKey) &&
        !e.shiftKey &&
        !e.isComposing
      ) {
        e.preventDefault();
        submit();
      }
    };
    $("go").disabled = false;
    $("state").textContent = "Local models ready";
    select("discover");
  }
  init().catch((e) => {
    $("state").textContent = "Models unavailable";
    $("intro").textContent =
      "Open the downloaded file in a recent Chrome, Safari, Edge or Firefox browser. " +
      e.message;
  });
})();
