"use strict";
const $ = (id) => document.getElementById(id);
const theme = [
  ["#eaf0ff", "#22429e"],
  ["#def5ee", "#106655"],
  ["#fff0dc", "#854708"],
  ["#f2eaff", "#6f3d9c"],
  ["#ffeaf0", "#a32b51"],
];
const sets = {
  plain: `Lisbon is the capital of Portugal.
Tokyo is the capital of Japan.
Oslo is the capital of Norway.
Lena was born in Nairobi.
Martin was born in Vienna.
Sofia was born in Lima.
Earth orbits the Sun.
Triton orbits Neptune.
Europa orbits Jupiter.`,
  invented: `[Mira] daxes [Ember].
[Nora] daxes [Sol].
[Rafi] daxes [Vega].
[Mira] velps [Ember].
[Nora] velps [Sol].
[Zara] velps [Orion].
[Dana] nivals [Terra].
[Kiran] nivals [Ceres].
[Tao] nivals [Reed].`,
  marked: `[Ira] is the founder of [Opal].
[Jon] is the founder of [Willow].
[May] is the founder of [Acorn].
[Dev] played for [Sparrows].
[Ada] played for [Owls].
[Max] played for [Hawks].`,
  mine: "",
};
sets.partial = sets.invented.replace(
  "[Nora] velps [Sol].",
  "[Bea] velps [Vesta].",
);
let net;
const el = (tag, css, s) => {
  const a = document.createElement(tag);
  a.className = css;
  a.textContent = s;
  return a;
};
function lines() {
  return $("input")
    .value.split(/\r?\n/)
    .map((x) => x.trim())
    .filter(Boolean);
}
function count() {
  $("lineCount").textContent = lines().length + " / 180 lines";
}
function clearResults() {
  $("groups").replaceChildren();
  $("total").textContent = "";
  $("source").textContent = "";
  $("error").textContent = "";
  $("overview").textContent = "Select Discover groups after editing the input.";
  count();
}
function edit(i) {
  const box = $("input"),
    a = box.value.split(/\n/);
  let offset = 0;
  for (let s of a) {
    if (s.trim() && i-- === 0) {
      box.focus();
      box.setSelectionRange(offset, offset + s.length);
      return;
    }
    offset += s.length + 1;
  }
}
function render(data) {
  const { records, groups } = data;
  const auto = records.filter((x) => !x.manual).length;
  $("total").textContent =
    groups.length + " groups · " + records.length + " pairs";
  $("source").textContent =
    auto + " automatic · " + (records.length - auto) + " marked by you";
  let bridge = records.find((r) => r.near.some((b) => b.boosted));
  $("overview").textContent = bridge
    ? "Local networks learned from repeated pairs. Open a row to see which pairs supplied evidence."
    : auto
      ? "Check the predicted names and their order. To correct a pair, mark both names with [brackets]."
      : "Open a row to compare the neural and word scores. Group titles come from the input.";
  const out = $("groups");
  out.replaceChildren();
  for (const [j, g] of groups.entries()) {
    const card = el("div", "tile", ""),
      [bg, ink] = theme[j % theme.length];
    card.style.setProperty("--pale", bg);
    card.style.setProperty("--ink", ink);
    const head = el("div", "tileHead", "");
    const phrases = [...new Set(g.map((x) => x.phrase).filter(Boolean))];
    let label = phrases.slice(0, 2).join(" / ") || "No middle phrase";
    if (phrases.length > 2) label += " +" + (phrases.length - 2);
    head.append(
      el("span", "cap", String(j + 1).padStart(2, "0")),
      el("h3", "", label),
      el("span", "count", g.length === 1 ? "single" : g.length + " pairs"),
    );
    card.append(head);
    for (const r of g) {
      const btn = el("button", "row", ""),
        pair = el("span", "pair", "");
      pair.append(
        el("span", "", r.names[0]),
        el("b", "", "→"),
        el("span", "", r.names[1]),
      );
      btn.append(
        el("span", "idx", String(r.i + 1).padStart(2, "0")),
        pair,
        el(
          "span",
          "mark",
          r.manual ? "Marked +" : r.weak ? "Check +" : "Auto +",
        ),
      );
      btn.setAttribute("aria-expanded", "false");
      const info = el("div", "detail", "");
      info.hidden = true;
      info.append(el("div", "line", r.line));
      const best = r.near[0],
        other = records[best.i];
      info.append(
        el("p", "", "Closest match · " + other.line),
        el(
          "small",
          "",
          "Neural cosine " +
            best.neural.toFixed(3) +
            " · Word cosine " +
            best.overlap.toFixed(3),
        ),
      );
      const match = r.near.find((v) => v.boosted);
      if (match) {
        const key = records[match.i].key;
        const names = records
          .filter(
            (x) =>
              x.key === r.key &&
              records.some(
                (y) =>
                  y.key === key &&
                  x.names.join("|").toLowerCase() ===
                    y.names.join("|").toLowerCase(),
              ),
          )
          .map((x) => x.names.join(" → "));
        info.append(
          el(
            "p",
            "evidence",
            "Shared pairs with “" +
              records[match.i].phrase +
              "” · " +
              [...new Set(names)].join(", "),
          ),
        );
        info.append(
          el(
            "small",
            "",
            "Local training changed the neural cosine from " +
              match.before.toFixed(3) +
              " to " +
              match.neural.toFixed(3) +
              ". Shared pairs can still express different relationships.",
          ),
        );
      }
      const editBtn = el("button", "", "Edit line " + (r.i + 1));
      editBtn.onclick = () => edit(r.i);
      info.append(editBtn);
      btn.onclick = () => {
        info.hidden = !info.hidden;
        btn.classList.toggle("open", !info.hidden);
        btn.setAttribute("aria-expanded", String(!info.hidden));
        btn.lastChild.textContent =
          btn.lastChild.textContent.slice(0, -1) + (info.hidden ? "+" : "−");
      };
      card.append(btn, info);
    }
    out.append(card);
  }
}
function run(move = false) {
  clearResults();
  try {
    const result = net.analyze(lines(), {
      mode: $("mode").value,
      repeat: $("repeat").checked,
    });
    render(result);
    if (move && window.innerWidth < 820)
      $("results").scrollIntoView({ block: "start", behavior: "smooth" });
  } catch (err) {
    $("error").textContent = err.message;
  }
}
$("run").onclick = () => run(true);
$("example").onchange = () => {
  $("input").value = sets[$("example").value];
  if (lines().length) run();
  else clearResults();
};
$("input").oninput = () => {
  $("example").value = "mine";
  clearResults();
};
$("clear").onclick = () => {
  $("input").value = "";
  $("example").value = "mine";
  clearResults();
  $("input").focus();
};
$("repeat").onchange = $("mode").onchange = () => {
  $("repeat").disabled = ["cut", "lexical"].includes($("mode").value);
  run();
};
const saved = "senseLabRelations1";
function local(fn) {
  try {
    fn();
  } catch {
    $("error").textContent =
      "Storage unavailable. The current editor still works.";
  }
}
$("save").onclick = () =>
  local(() => {
    if (!lines().length) {
      $("error").textContent = "Add text before saving.";
      return;
    }
    localStorage.setItem(saved, $("input").value);
    $("lineCount").textContent = "Saved locally";
  });
$("recall").onclick = () =>
  local(() => {
    const s = localStorage.getItem(saved);
    if (!s) {
      $("error").textContent = "No saved text in this browser.";
      return;
    }
    $("input").value = s;
    $("example").value = "mine";
    run();
  });
$("forget").onclick = () =>
  local(() => {
    localStorage.removeItem(saved);
    $("lineCount").textContent = "Storage cleared";
  });
$("input").value = sets.plain;
try {
  net = discoveryModel(
    encodeContext,
    mentionInput,
    selectMentions,
    communities,
    globalThis.relationWeights,
    globalThis.mentionWeights,
  );
  delete globalThis.relationWeights;
  delete globalThis.mentionWeights;
  $("buttonText").textContent = "Discover groups";
  $("run").disabled = false;
  run();
} catch (err) {
  $("error").textContent =
    "Model unavailable. Open the full download in a modern browser.";
}
