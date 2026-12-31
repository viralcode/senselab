"use strict";
const $ = (id) => document.getElementById(id);
function add(parent, tag, text, cl = "") {
  const node = document.createElement(tag);
  node.className = cl;
  node.textContent = text;
  parent.append(node);
  return node;
}
function status(msg = "", error = false) {
  $("status").className = error ? "error" : "";
  $("status").textContent = msg;
}
function tab(id) {
  for (const b of document.querySelectorAll("[data-tab]")) {
    const active = b.dataset.tab === id;
    b.setAttribute("aria-pressed", String(active));
    $(b.dataset.tab).hidden = !active;
  }
  status();
}
async function api(op, fields = {}) {
  const reply = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op, ...fields }),
  });
  if (!reply.headers.get("Content-Type")?.includes("application/json"))
    throw Error("Use the address shown by the local Python server.");
  const x = await reply.json();
  if (!reply.ok) throw Error(x.error);
  return x;
}
async function task(fn, msg = "Running on this computer…") {
  status(msg);
  const buttons = [...document.querySelectorAll("button")];
  buttons.forEach((e) => (e.disabled = true));
  try {
    const result = await fn();
    status(result || "");
  } catch (e) {
    status(e.message, true);
  } finally {
    buttons.forEach((e) => (e.disabled = false));
  }
}
async function log() {
  const rows = await api("history");
  $("log").replaceChildren();
  $("count").textContent = "(" + rows.length + ")";
  if (!rows.length) add($("log"), "p", "No experiences yet.");
  for (const x of rows) {
    const r = add($("log"), "div", "");
    add(r, "strong", x.question + " → " + x.answer);
    add(
      r,
      "p",
      [
        x.active ? "Active" : "Superseded",
        x.source,
        "trust " + x.trust,
        x.created + " UTC",
      ].join(" · "),
      "small",
    );
    const b = add(r, "button", "Reuse question");
    b.onclick = () => {
      tab("facts");
      $("topic").value = $("query").value = x.question;
      $("answer").value = x.answer;
      $("source").value = x.source;
      $("correct").checked = false;
      $("result").replaceChildren();
      $("next").value = "";
      $("answer").focus();
    };
  }
}
for (const b of document.querySelectorAll("[data-tab]"))
  b.onclick = () => tab(b.dataset.tab);
$("example").onclick = () => {
  $("topic").value = $("query").value = "Which station serves Orion?";
  $("answer").value = "Westport";
  $("source").value = "directory";
  $("correct").checked = false;
  $("next").value = "";
  $("result").replaceChildren();
  status("Example filled in. Save to teach the network.");
};
$("teach").onsubmit = (e) => {
  e.preventDefault();
  task(async () => {
    const question = $("topic").value.trim();
    await api("teach", {
      question,
      answer: $("answer").value,
      source: $("source").value,
      trust: Number($("trust").value),
      correct: $("correct").checked,
    });
    $("query").value = question;
    $("correct").checked = false;
    $("next").value = "";
    $("result").replaceChildren();
    await log();
    return "Saved locally. Generate answers to test the update.";
  });
};
function show(x, label) {
  const r = add(
    $("result"),
    "div",
    "",
    x.abstained || !x.agrees_with_record ? "problem" : "",
  );
  add(r, "div", label, "eyebrow");
  add(
    r,
    "p",
    x.abstained
      ? "Held back · " + x.abstained
      : x.answer || "(empty generation)",
    "answer",
  );
  if (!x.abstained && !x.agrees_with_record)
    add(
      r,
      "p",
      "The generated wording differs from the selected record. Check the evidence.",
      "small",
    );
  if (x.evidence.length) {
    add(
      r,
      "small",
      "Matched “" +
        x.evidence[0].question +
        "” · similarity " +
        x.similarity.toFixed(3),
    );
    for (const a of x.evidence)
      add(
        r,
        "p",
        a.answer + " · " + a.source + " · support " + a.score.toFixed(3),
        "small",
      );
  }
}
$("ask").onsubmit = (e) => {
  e.preventDefault();
  $("result").replaceChildren();
  task(async () => {
    const x = await api("ask", {
      question: $("query").value,
      second: $("next").value.trim(),
    });
    if (x.chain) {
      x.chain.forEach((s, i) => show(s, "Step " + (i + 1)));
      if (x.chain.length === 1)
        return "Stopped because the first answer was missing or differed from the record.";
    } else {
      show(x, "SenseLab · evidence graph");
      for (const [name, text] of [
        ["Conventional retrieval", x.retrieval],
        ["Language model alone", x.alone],
      ]) {
        const d = add($("result"), "div", "");
        add(d, "div", name, "eyebrow");
        add(d, "p", text || "(empty generation)");
      }
    }
  }, "Generating locally. The first run loads the language model…");
};
$("match").onsubmit = (e) => {
  e.preventDefault();
  $("comparison").replaceChildren();
  task(async () => {
    const groups = await api("compare", {
      query: $("candidate").value,
      examples: $("examples")
        .value.split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean),
    });
    for (const row of groups) {
      const d = add($("comparison"), "div", "");
      add(d, "strong", row.group + " · " + row.adapted.toFixed(3));
      add(
        d,
        "p",
        "MiniLM centroid " +
          row.centroid.toFixed(3) +
          " · projected " +
          row.projected.toFixed(3) +
          " · after local training " +
          row.adapted.toFixed(3),
        "small",
      );
    }
  });
};
let finder;
$("identify").onclick = () => {
  try {
    const w =
      $("candidate")
        .value.replace(/[\[\]]/g, "")
        .match(/[\p{L}\p{N}]+|[^\p{L}\p{N}\s]/gu) || [];
    finder ??= pointerModel(spanInput, adaptedWeights);
    const best = finder.rank(w)[0];
    for (let [i, j] of best.spans) {
      w[i] = "[" + w[i];
      w[j] += "]";
    }
    $("candidate").value = w.join(" ");
    $("pair").textContent =
      "Suggested: " +
      best.names.join(" → ") +
      ". Verify both boundaries before comparing. The comparison uses text order.";
  } catch (e) {
    status(e.message, true);
  }
};
task(log, "Reading local memory…");
