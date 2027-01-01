"use strict";
function experienceLab(L, model, finish = null) {
  function infer(pairs, delta = null, wide = true) {
    let total = 0,
      repairs = 0;
    for (let w of wide ? [6, 24, 96] : [6]) {
      const r = L.solve(pairs, model, delta, w, 4, 90 * w);
      total += r.total;
      repairs += r.repairs;
      if (r.code) return { ...r, total, repairs, width: w };
    }
    if (finish && wide) {
      const extra = finish(L, model, pairs, delta);
      return { ...extra, total: total + extra.total, repairs };
    }
    return { total, repairs, code: "" };
  }
  function loss(steps, delta) {
    return (
      steps.reduce(
        (s, { x, a }) =>
          s - Math.log(Math.max(1e-20, L.probs(L.policy(model, x, delta))[a])),
        0,
      ) / steps.length
    );
  }
  function learn(memory, pairs) {
    const answer = infer(pairs, memory.delta);
    if (!answer.steps?.length) throw Error("A nonempty plan must pass first.");
    const prior = memory.history.filter((p) => !L.same(p, pairs));
    if (prior.length >= 12)
      throw Error(
        "Memory has 12 lessons. Undo or clear before adding another.",
      );
    const past = prior.map((p) => infer(p, memory.delta));
    const replay = past.flatMap((r) => r.steps);
    const fresh = answer.steps;
    const delta = memory.delta
      ? memory.delta.map((r) => r.slice())
      : L.ops.map(() => fresh[0].x.map(() => 0));
    const before = loss(fresh, delta),
      old = loss(replay.length ? replay : fresh, delta);
    for (let i = 0; i < 6; i++) {
      for (let { x, a } of [...fresh, ...replay]) {
        const p = L.probs(L.policy(model, x, delta));
        const lr = 0.12 / (1 + x.reduce((s, v) => s + v * v, 0));
        for (let j = 0; j < delta.length; j++) {
          const scale = lr * (Number(j === a) - p[j]);
          for (let k = 0; k < x.length; k++) delta[j][k] += x[k] * scale;
        }
      }
    }
    const after = loss(fresh, delta);
    if (
      !(after < before) ||
      (replay.length && loss(replay, delta) > old + 0.025)
    )
      throw Error("Update rolled back. The learning or replay check failed.");
    // Exact program retention is stronger than checking the saved outputs alone.
    for (const [i, p] of [...prior, pairs].entries()) {
      if (infer(p, delta).code !== (past[i] || answer).code)
        throw Error(
          "Update rolled back because it changed a verified program.",
        );
    }
    return { delta, history: [...prior, pairs], before, after };
  }
  return { learn, infer };
}
if (typeof module !== "undefined") module.exports = experienceLab;
