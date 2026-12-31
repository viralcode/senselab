"use strict";
// Small structural simulators. Only the experiment runner can call oracle().
const Worlds = (() => {
  const all = Array.from({ length: 64 }, (_, i) => i);
  const bit = (x, k) => (x >> k) & 1;
  function rng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (Math.imul(1664525, s) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  function shuffle(xs, r) {
    const a = xs.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
  const meta = [
    [
      "Drop test",
      "Does the object break?",
      "High drop|Brittle|Hard floor|Padding|Heavy|Painted",
      "Breaks",
      "Intact",
    ],
    [
      "Switchboard",
      "Will the lamp turn on?",
      "Switch A|Switch B|Switch C|Switch D|Switch E|Switch F",
      "Lit",
      "Dark",
    ],
    [
      "Invented language",
      "Is the sentence grammatical?",
      "Plural noun|Plural verb|Past tense|Time marker|Adjective|Question",
      "Valid",
      "Invalid",
    ],
    [
      "Ecosystem",
      "Does the seedling survive?",
      "Water|Light|Pests|Predator|Fertilizer|Shade",
      "Survives",
      "Wilts",
    ],
    [
      "Object handling",
      "Does the crate move?",
      "Push|Pull|Locked|Key|Slope|Brake",
      "Moves",
      "Still",
    ],
    [
      "Cooperation",
      "Does the partner cooperate?",
      "Share|Promise|Sanction|Prior help|Witness|Scarcity",
      "Cooperates",
      "Declines",
    ],
    [
      "Changing circuit",
      "Will the hidden circuit activate?",
      "Input A|Input B|Input C|Input D|Input E|Input F",
      "Active",
      "Inactive",
    ],
  ].map(([name, q, inputs, yes, no]) => ({
    name,
    q,
    inputs: inputs.split("|"),
    yes,
    no,
  }));
  function oracle(world, seed, x, time) {
    const [a, b, c, d, e, f] = [0, 1, 2, 3, 4, 5].map((i) => bit(x, i));
    const variant = seed % 3;
    if (world === 0) {
      const energy =
        (a ? 5 : 1) * (e ? 1.5 : 1) * (c ? 1 : 0.47) * (d ? 0.36 : 1);
      return +(energy > (b ? 1.15 : 4.1) + variant * 0.32);
    }
    if (world === 1 || world === 6) {
      const order = shuffle(
        [0, 1, 2, 3, 4, 5],
        rng(Math.imul(seed + 7, 393241)),
      );
      const [p, q, r, s, t, u] = order.map((i) => bit(x, i));
      const main =
        variant === 0 ? p ^ q : variant === 1 ? p && q : (p || q) && !r;
      return +(world === 6 && Math.floor(time / 24) % 2 ? (s && t) || u : main);
    }
    if (world === 2)
      return +((a === b) === (variant !== 1) && (!c || d || variant === 2));
    if (world === 3)
      return +(a && (b || e) && (!c || d) && (!f || b || variant === 0));
    if (world === 4)
      return +((a !== b || e) && (!c || d) && (!f || (a && variant === 1)));
    if (world === 5)
      return +(
        2 * a + b + c + 2 * d + e - 2 * f >=
        3 + (variant === 2 ? 1 : 0)
      );
    throw Error("Unknown world");
  }
  function observe(world, seed, x, time) {
    // There are two sensors. The unreliable reporter makes independently seeded mistakes.
    const r = rng(
      (Math.imul(seed + 5, 214013) ^
        Math.imul(time + 19, 1000003) ^
        Math.imul(world + 1, 314159)) >>>
        0,
    );
    const weak = world === 5 ? time % 2 === 0 : time % 7 === 6;
    const trust = weak ? 0.68 : 0.99;
    r();
    r();
    return {
      x,
      y: oracle(world, seed, x, time) ^ +(r() > trust),
      trust,
      source: weak ? "Observer" : "Instrument",
    };
  }
  return { all, bit, meta, rng, shuffle, oracle, observe };
})();
if (typeof module !== "undefined") module.exports = Worlds;
