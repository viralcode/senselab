"use strict";
const $ = (id) => document.getElementById(id);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const pct = (p) => (p < 0.001 && p > 0 ? "<0.1%" : (p * 100).toFixed(1) + "%");
function add(el, tag, text, cls) {
  const child = document.createElement(tag);
  child.textContent = text;
  if (cls) child.className = cls;
  el.append(child);
  return child;
}
let model,
  busy = false,
  stop = false;
function select(button, record) {
  document
    .querySelectorAll("#output button")
    .forEach((el) => el.classList.toggle("active", button === el));
  $("selected").textContent = button.textContent;
  const { share, alternatives, peers, linked, word, base, p } = record;
  $("hint").textContent = linked
    ? "Base " + pct(base) + "  →  linked " + pct(p)
    : "Memory disabled for this run.";
  $("meter").style.width = share * 100 + "%";
  $("share").textContent = "Memory " + pct(share);
  $("base").textContent = "Base " + pct(1 - share);
  const cand = $("candidates");
  cand.replaceChildren();
  const t = add(cand, "table", ""),
    tr = add(t, "tr", "");
  for (const x of ["Word", "Base", linked ? "Linked" : "Used"]) add(tr, "th", x);
  for (const a of alternatives) {
    const row = add(t, "tr", "");
    add(row, "td", a.word + (word === a.word ? " ✓" : ""));
    add(row, "td", pct(a.base));
    add(row, "td", pct(a.p));
  }
  add(cand, "small", "Before sampling · ✓ generated word");
  const sources = $("sources");
  sources.replaceChildren();
  if (!peers.length)
    add(
      sources,
      "p",
      linked
        ? "No matching passage prefix. This word came from the base model alone."
        : "Turn on memories and regenerate to see passage votes.",
      "tiny",
    );
  for (const n of peers.sort((a, b) => b.mass - a.mass)) {
    const item = add(sources, "div", "", "source");
    add(item, "b", n.source + " · #" + n.row);
    add(
      item,
      "span",
      n.depth + " words matched · " + pct(n.mass * (1 - share)) + " for “" + n.word + "”",
    );
  }
}
function lock(on) {
  busy = on;
  for (const item of document.querySelectorAll("textarea,input,select,.suggest button"))
    item.disabled = on;
  $("go").textContent = on ? "Stop" : "Generate →";
}
async function run() {
  if (busy) {
    stop = true;
    return;
  }
  const prompt = $("prompt").value.trim(),
    seed = Number($("seed").value),
    words = SenseLab.plain(prompt);
  if (!words.length || words.length > 63) {
    $("note").textContent = "Enter 1 to 63 English words.";
    return;
  }
  if (!$("seed").value || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
    $("note").textContent = "Enter a whole-number seed between 0 and 4294967295.";
    return;
  }
  lock(true);
  stop = false;
  try {
    const rand = SenseLab.rng(seed),
      temp = Number($("temp").value),
      len = Number($("length").value),
      linked = $("linked").checked;
    const state = model.state(prompt);
    $("note").textContent = state.unknown
      ? state.unknown +
        " prompt word(s) outside the vocabulary. The model uses an unknown token for each."
      : "";
    const out = $("output");
    out.replaceChildren();
    add(out, "span", prompt).id = "prefix";
    $("copy").hidden = true;
    for (let i = 0; i < len && !stop; i++) {
      const { p, base, peers, share, banned } = state.next(linked);
      const id = SenseLab.sample(p, state.ctx, temp, rand, banned),
        word = model.vocab[id];
      const top = [];
      for (let j = 1; j < p.length; j++) {
        if (top.length === 4 && p[j] <= p[top.at(-1)]) continue;
        top.push(j);
        top.sort((a, b) => p[b] - p[a]);
        if (top.length > 4) top.pop();
      }
      if (!top.includes(id)) top.push(id);
      const alternatives = top.map((j) => ({ word: model.vocab[j], p: p[j], base: base[j] }));
      const record = { alternatives, peers, linked, word, share, base: base[id], p: p[id] };
      out.append(" ");
      const b = add(out, "button", word);
      b.onclick = () => select(b, record);
      select(b, record);
      state.feed(id);
      $("progress").textContent =
        (linked ? "Linked" : "Base") + " · " + (i + 1) + " / " + len + " words";
      await pause(55);
    }
    $("copy").hidden = false;
  } catch (e) {
    $("note").textContent = e.message;
  } finally {
    lock(false);
  }
}
$("go").onclick = run;
$("temp").oninput = () => ($("tempVal").textContent = Number($("temp").value).toFixed(2));
for (const button of document.querySelectorAll(".suggest button"))
  button.onclick = () => {
    $("prompt").value = button.textContent;
    $("prompt").focus();
  };
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("output").textContent);
    $("copy").textContent = "Copied";
    await pause(1300);
    $("copy").textContent = "Copy text";
  } catch {
    const r = document.createRange();
    r.selectNodeContents($("output"));
    getSelection().removeAllRanges();
    getSelection().addRange(r);
    $("note").textContent = "Text selected. Use Copy in your browser.";
  }
};
setTimeout(() => {
  try {
    model = SenseLab.makeModel(globalThis.senseCheckpoint);
    delete globalThis.senseCheckpoint;
    $("status").textContent = "Ready · on device";
    $("go").disabled = false;
  } catch (e) {
    $("status").textContent = "Model unavailable";
    $("note").textContent = "Open the complete downloaded demo in a browser. " + e.message;
  }
}, 20);
