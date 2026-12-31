"use strict";
const $ = (id) => document.getElementById(id),
  examples = [
    $("prompt").value,
    "A mother went to the river to",
    "The king sent a messenger to",
    "When the sun rose over the mountains",
    "Tom lost his favorite red ball in the park.",
    "One night, a small rabbit heard a strange sound.",
  ];
let model,
  writer,
  running = false,
  stop = false,
  last = 0;
function elem(type, text) {
  const e = document.createElement(type);
  e.textContent = text;
  return e;
}
function preview() {
  $("start").textContent = $("prompt").value.trim();
  $("rest").textContent = " Your continuation will appear here.";
  $("rest").className = "empty";
  $("copy").disabled = true;
  $("other").hidden = true;
  $("title").textContent = "Your story";
  $("progress").textContent =
    "The opening appears in green. Generated text appears in black.";
  $("tags").replaceChildren();
  $("inspect").hidden = true;
  $("hint").textContent =
    "A topic can influence a word without appearing in the story.";
}
$("prompt").oninput = preview;
$("another").onclick = () => {
  last = (last + 1) % examples.length;
  $("prompt").value = examples[last];
  preview();
};
const memoryKey = "senseStoryNote1";
try {
  $("recall").value = localStorage.getItem(memoryKey) || "";
  if ($("recall").value) $("recall").closest("details").open = true;
} catch {}
$("save").onclick = () => {
  try {
    localStorage.setItem(memoryKey, $("recall").value.trim());
    $("saved").textContent =
      "Saved. This note is used even when the panel is closed.";
  } catch {
    $("saved").textContent =
      "Storage unavailable. The note still works during this visit.";
  }
};
$("clear").onclick = () => {
  $("recall").value = "";
  try {
    localStorage.removeItem(memoryKey);
    $("saved").textContent = "Note removed.";
  } catch {
    $("saved").textContent = "Storage unavailable. Cleared for this visit.";
  }
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("output").textContent);
    $("copy").textContent = "Copied";
    setTimeout(() => ($("copy").textContent = "Copy text"), 1400);
  } catch {
    const r = document.createRange();
    r.selectNodeContents($("output"));
    getSelection().removeAllRanges();
    getSelection().addRange(r);
    $("progress").textContent =
      "Text selected. Use your browser’s Copy command.";
  }
};
function showPlan(pl, linked) {
  $("peers").replaceChildren();
  $("tags").replaceChildren();
  $("inspect").hidden = true;
  if (!linked || !pl.q.length) {
    $("hint").textContent = linked
      ? "No recognized topic tokens. The Transformer is writing alone."
      : "Connected memories are off. The Transformer is writing alone.";
    return;
  }
  $("tags").replaceChildren(...pl.words.map((w) => elem("span", w)));
  $("hint").textContent =
    "Likely topic tokens for the next passage. The model may use different words.";
  $("inspect").hidden = false;
  for (const p of pl.peers) {
    const row = elem("div", "");
    row.className = "peer";
    row.append(
      elem("span", "#" + p.row),
      elem("span", p.terms.join(" · ")),
      elem("span", p.weight.toFixed(3)),
    );
    $("peers").append(row);
  }
}
function lock(active) {
  running = active;
  for (let e of document.querySelectorAll(
    ".form input,.form select,.form textarea,.form button:not(#go)",
  ))
    e.disabled = active;
  $("goText").textContent = active ? "Stop writing" : "Continue story";
}
function display(o) {
  $("rest").textContent = o.text || "";
  $("title").textContent = "Story · seed " + o.seed;
  $("copy").disabled = !o.text;
  $("progress").textContent = o.text
    ? o.generated +
      " tokens sampled · " +
      o.changes +
      " top predictions changed by memory" +
      (o.trimmed ? " · unfinished tail hidden" : "") +
      ($("recall").value.trim() ? " · personal note used" : "")
    : "The model chose to stop. Try another opening or seed.";
}
$("go").onclick = async () => {
  if (running) {
    stop = true;
    return;
  }
  $("note").textContent = "";
  const prompt = $("prompt").value.trim(),
    seed = Number($("seed").value),
    limit = Number($("length").value),
    note = $("recall").value.trim(),
    linked = $("linked").checked;
  const count = $("review").checked ? 2 : 1;
  if (!prompt || !/[a-z]/i.test(prompt)) {
    $("note").textContent = "Enter an English opening.";
    return;
  }
  if (!$("seed").value || !$("seed").checkValidity()) {
    $("note").textContent = "Choose a whole number from 0 to 999999.";
    return;
  }
  try {
    model.encode((note ? note + " " : "") + prompt);
  } catch (e) {
    $("note").textContent = e.message;
    return;
  }
  lock(true);
  stop = false;
  preview();
  $("rest").className = "";
  $("rest").textContent = "";
  $("drafts").replaceChildren();
  const results = [];
  let tick = performance.now();
  try {
    for (let j = 0; j < count; j++) {
      $("title").textContent = "Writing draft " + (j + 1) + " of " + count;
      $("rest").textContent = "";
      $("progress").textContent = "Reading the opening…";
      const it = writer.draft(prompt, { seed: seed + j, limit, note, linked });
      while (true) {
        if (stop) {
          $("progress").textContent =
            "Stopped. You can change the settings and try again.";
          $("title").textContent = "Partial draft";
          $("copy").disabled = !$("rest").textContent;
          return;
        }
        const r = it.next();
        if (r.done) {
          results.push(r.value);
          break;
        }
        const v = r.value;
        if (v.phase === "plan") showPlan(v.pl, linked);
        if (v.phase === "text") {
          $("rest").textContent = v.raw;
          $("progress").textContent = v.count + " tokens sampled";
        }
        if (performance.now() - tick > 35 || v.phase === "plan") {
          await new Promise((resolve) => setTimeout(resolve, 1));
          tick = performance.now();
        }
      }
    }
    results.sort((a, b) => b.review.score - a.review.score);
    display(results[0]);
    $("other").hidden = count === 1;
    for (let d of results) {
      const box = elem("div", "");
      box.className = "draft";
      box.append(
        elem("strong", "Seed " + d.seed + " · score " + d.review.score),
        elem(
          "small",
          d.review.anchors +
            " opening topics repeated · " +
            d.review.forecast +
            " predicted topics used · " +
            d.review.repeats +
            " repeated four-word phrases",
        ),
        elem("p", prompt + d.text),
      );
      const button = elem("button", "Use this draft");
      button.onclick = () => display(d);
      box.append(button);
      $("drafts").append(box);
    }
    $("drafts").append(
      elem(
        "small",
        "Scoring rewards topic overlap and a complete ending. It penalizes repeated phrases, unpaired quotation marks and very short drafts. It cannot verify meaning or facts.",
      ),
    );
  } catch (e) {
    $("note").textContent = e.message;
  } finally {
    lock(false);
  }
};
preview();
try {
  model = storyModel(globalThis.storyWeights, makeRouter);
  delete globalThis.storyWeights;
  writer = storyWriter(model, globalThis.planStrength);
  $("go").disabled = false;
  lock(false);
} catch (e) {
  $("note").textContent =
    "Model could not load. Open the complete download in a modern browser.";
}
