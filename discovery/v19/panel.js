function discoveryPanel({
  box,
  rows,
  solver,
  el,
  btn,
  highlighted,
  details,
  submit,
  guided,
}) {
  const found = solver.search(rows, guided);
  if (!found.matches)
    throw Error(
      "No loop in this search fits every example. Check the results or try a rule that takes a single pass through the list.",
    );
  el(
    box,
    "div",
    "Candidate program · " + rows.length + " examples matched",
    "tag",
  );
  el(box, "h2", "A loop that fits your examples");
  const n = found.matches;
  el(
    box,
    "p",
    n.toLocaleString() +
      " of " +
      found.total.toLocaleString() +
      " programs fit. " +
      (n > 1
        ? "Some may be equivalent."
        : "Other rules outside this search may also fit."),
    "muted",
  );
  highlighted(box, found.source);
  const bar = el(box, "div", "", "row");
  const file =
    found.source +
    "\n" +
    rows
      .map(([xs, y]) => "assert solve(" + JSON.stringify(xs) + ") == " + y)
      .join("\n") +
    "\n";
  btn(bar, "Save .py", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([file], { type: "text/plain;charset=utf-8" }),
    );
    a.download = "discovered.py";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });
  el(bar, "small", "Includes a test for each example");
  if (found.challenge && rows.length < 16) {
    const { xs, a, b, alternative } = found.challenge;
    const card = el(box, "div", "", "sub compare");
    el(card, "div", "Teach it one more case", "tag");
    el(card, "h3", "What should " + JSON.stringify(xs) + " return?");
    el(
      card,
      "p",
      "Two matching programs disagree. Choose the answer you expect or enter your own.",
      "muted",
    );
    const actions = el(card, "div", "", "chain");
    function add(y) {
      const q = document.getElementById("q");
      q.value = rows
        .concat([[xs, y]])
        .map(([x, y]) => JSON.stringify(x) + " → " + y)
        .join("\n");
      q.rows = Math.min(9, rows.length + 1);
      submit();
    }
    btn(actions, String(a), () => add(a));
    btn(actions, String(b), () => add(b));
    const other = el(actions, "input");
    other.type = "text";
    other.placeholder = "Other";
    other.setAttribute("aria-label", "Another expected result");
    const warn = el(card, "small");
    function custom() {
      if (
        !/^-?\d+$/.test(other.value.trim()) ||
        Math.abs(+other.value) > 1e12
      ) {
        warn.textContent = "Enter an integer within ±10¹².";
        return;
      }
      add(+other.value);
    }
    btn(actions, "Add", custom);
    other.onkeydown = (e) => {
      if (e.key === "Enter") custom();
    };
    highlighted(details(card, "Compare the other rule"), alternative);
  } else
    el(
      box,
      "p",
      rows.length === 16
        ? "At the 16-example limit. Edit a line to teach another case."
        : "No disagreement found in the short probe search. Try a list of your own.",
      "sub",
    );
  el(box, "h3", "Test a new list");
  const row = el(box, "div", "", "chain");
  const input = el(row, "input");
  input.className = "probe";
  input.value = "[3, -5, 4, 2, -1]";
  input.setAttribute("aria-label", "New list");
  const result = el(box, "div");
  const test = () => {
    result.replaceChildren();
    try {
      const q = input.value.trim();
      if (!/^\[[\d,\s-]*\]$/.test(q))
        throw Error("Enter one list of integers in brackets.");
      const xs = solver.parse(q + " → 0", 1)[0][0];
      const { t, y } = found.trace(xs);
      if (y === null) throw Error("Result outside the supported range.");
      el(result, "div", String(y), "answer");
      if (t.length) {
        const det = details(result, "Trace each loop iteration");
        const tab = el(det, "table"),
          head = el(tab, "tr");
        for (let h of ["Step", "x", "Prev", "Before", "After", "Peak"])
          el(head, "th", h);
        for (let line of t) {
          let row = el(tab, "tr");
          for (let v of line) el(row, "td", String(v));
        }
      }
    } catch (e) {
      el(result, "p", e.message);
    }
  };
  btn(row, "Run rule", test);
  input.onkeydown = (e) => {
    if (e.key === "Enter") test();
  };
  test();
  const how = details(box, "How SenseLab chose this rule");
  el(
    how,
    "p",
    guided
      ? "A neural network predicts likely ingredients from your examples. Its top signals were " +
          found.topTags.join(", ") +
          ". A score combines these predictions with a preference for short rules."
      : "The simplest-first setting ranks shorter rules ahead of longer ones without using the neural scores.",
  );
  el(
    how,
    "p",
    "Every candidate uses a fixed loop. At each step x is the current number, p is the previous number, i is the position and s is the running state. The output can be the last state or the highest state starting from zero. The browser checks these rules directly and exports the winner as Python. It never executes arbitrary code.",
  );
}
