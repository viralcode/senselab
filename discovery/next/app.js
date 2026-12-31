"use strict";
(() => {
  const $ = (id) => document.getElementById(id),
    blocked = new Set(),
    cache = new Map();
  function el(parent, type, txt, cl) {
    const n = document.createElement(type);
    n.textContent = txt;
    if (cl) n.className = cl;
    parent.append(n);
    return n;
  }
  function analyze() {
    $("output").replaceChildren();
    $("links").replaceChildren();
    $("error").textContent = "";
    try {
      const key = $("version").value + String($("peer").checked);
      if (!cache.has(key)) {
        cache.clear();
        const ptr = pointerModel(
          spanInput,
          $("version").value === "adapted" ? adaptedWeights : spanWeights,
        );
        cache.set(
          key,
          improvedModel(
            discoveryModel,
            encodeContext,
            communities,
            ptr,
            relationWeights,
            trustWeights,
            refineWeights,
            { useRefiner: $("peer").checked, blocked },
          ),
        );
      }
      const lines = $("lines")
        .value.split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      const { records, decisions } = cache.get(key).analyze(lines);
      if (!decisions.length)
        el(
          $("links"),
          "p",
          "No shared pair to learn from. Review the candidates below.",
          "note",
        );
      for (let d of decisions) {
        const a = el($("links"), "article", ""),
          r = el(a, "div", "", "row");
        el(r, "b", d.b.slice(1) + " ↔ " + d.a.slice(1));
        el(
          r,
          "span",
          d.reason ? "Held back" : "Update",
          "tag" + (d.reason ? "" : " ok"),
        );
        el(
          a,
          "p",
          d.n +
            " shared marked pairs · strongest rival " +
            d.rival +
            " · model score " +
            d.score.toFixed(4),
        );
        if (d.reason) el(a, "p", d.reason);
        const pair = records
          .find((r) => r.key === d.a)
          ?.near.find((v) => records[v.i].key === d.b);
        if (pair)
          el(
            a,
            "p",
            "Similarity across expressions " +
              pair.before.toFixed(3) +
              " → " +
              pair.neural.toFixed(3),
          );
        if (!d.reason || blocked.has(d.veto)) {
          const b = el(
            a,
            "button",
            d.reason ? "Allow review again" : "Block this link",
          );
          b.onclick = () => {
            if (blocked.has(d.veto)) blocked.delete(d.veto);
            else blocked.add(d.veto);
            analyze();
          };
        }
      }
      el($("output"), "div", records.length + " observations", "eyebrow");
      for (let r of records) {
        const a = el($("output"), "article", ""),
          row = el(a, "div", "", "row");
        el(row, "b", r.i + 1 + ". " + r.names.join(" → "));
        el(
          row,
          "span",
          r.manual ? "Marked" : "Candidate",
          "tag" + (r.manual ? " ok" : ""),
        );
        el(a, "p", r.line);
        const near = r.near[0];
        el(
          a,
          "small",
          "Nearest line " +
            (near.i + 1) +
            " · " +
            near.before.toFixed(3) +
            " → " +
            near.neural.toFixed(3),
        );
        if (!r.manual) {
          const d = el(a, "details", "");
          el(d, "summary", "Other possible pairs");
          for (let alt of r.alternatives) el(d, "p", alt.names.join(" → "));
        }
      }
    } catch (e) {
      $("error").textContent = e.message;
    }
  }
  function load(sample) {
    const names = [
        "Ada",
        "Bo",
        "Mina",
        "Ivy",
        "Noor",
        "Uma",
        "Joe",
        "Ren",
        "Ana",
      ],
      objects = [
        "Orion",
        "Beacon",
        "Nova",
        "Cove",
        "Ember",
        "Ridge",
        "Lake",
        "Park",
        "Farm",
      ];
    const lines = [];
    function add(verb, start, end) {
      for (let i = start; i < end; i++)
        lines.push("[" + names[i] + "] " + verb + " [" + objects[i] + "].");
    }
    if (sample === "auto")
      lines.push(
        "Richard Bonelli was an American operatic baritone.",
        "NGC 331 is a spiral galaxy in the constellation Cetus.",
        "Marie Curie was born in Warsaw.",
        "Ada Lovelace was born in London.",
      );
    if (sample === "mixed" || sample === "tie") {
      const n = sample === "tie" ? 3 : 5;
      add("daxes", 0, n);
      if (sample === "mixed") {
        add("daxes", 7, 9);
        lines.push("[Tess] daxes [Elm].", "[Tim] welps [Vale].");
      }
      add("welps", 0, 7 - (sample === "tie" ? 1 : 0));
      add("fins", n, sample === "tie" ? 6 : 7);
    }
    if (sample === "trap") {
      add("owns", 0, 4);
      add("repairs", 0, 4);
    }
    $("lines").value = lines.join("\n");
    blocked.clear();
    $("hint").textContent = {
      auto: "Try both finders. Each returns up to five candidates per sentence.",
      mixed: "Five pairs support one link. Two favor a rival.",
      tie: "Both links have three supporting pairs. Watch what happens to the updates.",
      trap: "The same people own and repair the same items. The model can mistake the two relationships for one. Try blocking the link.",
    }[sample];
    analyze();
  }
  for (let id of ["auto", "mixed", "tie", "trap"])
    $(id).onclick = () => load(id);
  $("run").onclick = analyze;
  $("version").onchange = analyze;
  $("peer").onchange = analyze;
  $("lines").oninput = () => {
    $("hint").textContent = "Edited input. Analyze again to refresh.";
    $("output").replaceChildren();
    $("links").replaceChildren();
  };
  load("auto");
})();
