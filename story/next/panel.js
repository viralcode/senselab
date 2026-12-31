"use strict";
const storyFacts = (() => {
  const bank = eventMemory(storyEvents, globalThis.eventWeights);
  const prompts = [
    "Mia had a green kite. Leo had a red kite. Mia gave her kite to Noah. Noah's kite was",
    "Kira had a yellow coat. Kira painted the coat blue. Kira's coat is",
    "Ben had a red ball. Ben gave the ball to Ann. Ann handed the ball to Max. Max's ball was",
    "Ava had a blue book. Jon had a green book. What color is Ava's book?",
    "Lily found a little bird with a broken wing.",
    "Tom lost his favorite red ball in the park.",
  ];
  const byId = (id) => document.getElementById(id);
  function draw() {
    const enabled = byId("facts").checked;
    const input =
      byId("recall").value.trim() + "\n" + byId("prompt").value.trim();
    const r = bank.ask(input),
      bar = byId("answer"),
      info = byId("bindingInfo"),
      trace = byId("trace"),
      explain = byId("explain");
    byId("effect").textContent = "";
    bar.textContent = !enabled
      ? "Tracking is off"
      : !r
        ? "Try a color question"
        : r.answer
          ? r.answer[0].toUpperCase() + r.answer.slice(1)
          : "Unknown";
    trace.replaceChildren();
    explain.hidden = !enabled || !r?.history.length;
    byId("swatch").hidden = !(enabled && r?.answer);
    if (r?.answer) byId("swatch").style.background = r.answer;
    if (!enabled)
      info.textContent =
        "The story model will write without ownership tracking.";
    else if (!r)
      info.textContent =
        "Name both the person and the object. Try ending with “What color is Mia’s kite?” or “Mia’s kite was”.";
    else {
      info.textContent = r.answer
        ? "Learned prediction for " +
          r.name +
          "’s " +
          r.object +
          ". Check the events below."
        : "No reliable color for " +
          r.name +
          "’s " +
          r.object +
          ". Any continuation is a guess.";
      for (const item of r.history) {
        let li = document.createElement("li");
        li.textContent = item.line;
        const detail = document.createElement("small");
        detail.textContent = item.changes
          .map(
            (c) =>
              c.name +
              " · " +
              c.action +
              (c.from ? " from " + c.from : "") +
              (c.answer ? " · " + c.answer : ""),
          )
          .join(" / ");
        li.append(detail);
        trace.append(li);
      }
    }
  }
  function report(o) {
    const r = o.reads?.[0];
    byId("effect").textContent = r
      ? "First token of “" +
        r.answer +
        "” before sampling · " +
        (100 * r.before).toFixed(2) +
        "% without tracking · " +
        (100 * r.after).toFixed(2) +
        "% with tracking"
      : "No color adjustment in this draft.";
  }
  function setup() {
    for (const id of ["facts", "recall", "prompt"])
      byId(id).addEventListener("input", draw);
    byId("clear").addEventListener("click", draw);
    byId("another").addEventListener("click", draw);
    draw();
  }
  function create(weights, makeModel, router) {
    Object.assign(weights.decoder, globalThis.refitWeights);
    return storyUpgrade(
      makeModel(weights, router),
      weights,
      globalThis.extraMerges,
      bank,
    );
  }
  return { prompts, setup, report, draw, create };
})();
