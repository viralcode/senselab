"use strict";
const fs = require("fs"),
  e = require("./events");
const names =
  "Eva Nate Grace Oliver Ivy Max Ada Finn Zoe Ryan Jade Alex Oscar Sarah Cole Amir".split(
    " ",
  );
const objects =
  "cup bag hat bike boat car doll kite sock box pen toy shirt scarf book coat".split(
    " ",
  );
const trials = 60000,
  steps = 8,
  slots = 8,
  width = e.words.length + 6;
const X = Buffer.alloc(trials * steps * slots * width),
  edges = Buffer.alloc(trials * steps * slots),
  labels = Buffer.alloc(trials * steps * slots),
  color = Buffer.alloc(trials * steps);
let seed = 410;
const choose = (n) => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return Math.floor((seed / 4294967296) * n);
};
const pick = (a) => a[choose(a.length)];
function sample(a, n) {
  const v = new Set();
  while (v.size < n) v.add(pick(a));
  return [...v];
}
fs.mkdirSync("work", { recursive: true });
const example = [];
for (let i = 0; i < trials; i++) {
  const ns = sample(names, 4),
    os = sample(objects, 2),
    state = new Uint8Array(8),
    trace = [];
  for (let t = 0; t < steps; t++) {
    const choices = Array.from({ length: slots }, (_, k) => k).filter(
      (k) => state[k],
    );
    const action = t < 2 ? 0 : choose(12);
    const index =
      choices.length && action >= 3 && action <= 7 ? pick(choices) : choose(8);
    const a = index >> 1,
      j = index % 2,
      b = (a + 1 + choose(3)) % 4,
      A = ns[a],
      B = ns[b],
      o = os[j],
      c = pick(e.colors.slice(0, 10));
    let s;
    if (action < 3) {
      s = pick([
        `${A} had a ${c} ${o}`,
        `${A} has a ${c} ${o}`,
        `${A} bought a new ${c} ${o}`,
        `${A} owns a ${c} ${o}`,
        `${A} found a ${c} ${o}`,
        `${A}'s ${o} was ${c}`,
        `${A} got a ${c} ${o}`,
        `${A} brought a ${c} ${o} home`,
        `${A} carried a ${c} ${o}`,
      ]);
      state[index] = 1 + e.colors.indexOf(c);
    } else if (action < 5) {
      s = pick([
        `${A} painted the ${o} ${c}`,
        `Actually, ${A}'s ${o} was ${c}`,
        `${A}'s ${o} is now ${c}`,
        `${A} changed the ${o} to ${c}`,
        `${A} dyed the ${o} ${c}`,
      ]);
      state[index] = 1 + e.colors.indexOf(c);
    } else if (action < 7) {
      s = pick([
        `${A} gave the ${o} to ${B}`,
        `${A} handed ${B} the ${o}`,
        `${A} sent the ${o} to ${B}`,
        `${A} passed the ${o} to ${B}`,
        `${A} sold the ${o} to ${B}`,
        `${B} received the ${o} from ${A}`,
        `${B} took the ${o} from ${A}`,
      ]);
      state[b * 2 + j] = state[index];
      state[index] = 0;
    } else if (action === 7) {
      s = pick([
        `${A} lost the ${o}`,
        `${A} threw the ${o} away`,
        `${A} no longer has the ${o}`,
        `${A} dropped the ${o}`,
      ]);
      state[index] = 0;
    } else {
      s = pick([
        `If ${A} handed over the ${o} to ${B} the day would be great`,
        `${A} might have sold the ${o} to ${B}`,
        `${A} would have painted the ${o} ${c}`,
        `${A} could have sent ${B} the ${o}`,
        `${A} wished for a ${c} ${o}`,
        `${A} wished the ${o} was ${c} instead`,
        `${A} thought about the ${o}`,
        `${A} and ${B} talked about the ${o}`,
        `${A} showed ${B} the ${o}`,
        `${A} hoped to have a ${c} ${o}`,
        `${A} planned to get a ${c} ${o}`,
        `${A}'s ${o} was very pretty`,
        `${A}'s ${o} was a nice one`,
        `${A} never gave the ${o} to ${B}`,
        `${A} didn't have a ${c} ${o}`,
        `${A} had the ${o}`,
        `${A} will give the ${o} to ${B}`,
        `${A} saw ${B} with a ${c} ${o}`,
        `${A} wanted a ${c} ${o}`,
        `${A} saw a ${c} ${o}`,
        `${A} never had a ${c} ${o}`,
        `${A} didn't give the ${o} to ${B}`,
        `${A} almost gave the ${o} to ${B}`,
        `${A} didn't paint the ${o} ${c}`,
        `${A} looked at a ${c} ${o}`,
        `${A} liked the ${c} ${o}`,
        `${A} imagined a ${c} ${o}`,
        `${A} dreamed about a ${c} ${o}`,
        `${A} asked ${B} about the ${o}`,
        `${A} and ${B} played outside`,
        `The sky was ${c}`,
        `${A} was hungry`,
      ]);
    }
    const d = e.describe(s, ns, os),
      q = i * steps + t;
    color[q] = d.color;
    for (let r = 0; r < slots; r++) {
      const z = q * slots + r;
      edges[z] = 1 + d.edges[r];
      labels[z] = state[r];
      X.set(d.features[r], z * width);
    }
    if (i < 3) trace.push([s, [...state]]);
  }
  if (i < 3) example.push({ ns, os, trace });
}
for (const [key, v] of Object.entries({ X, edges, labels, color }))
  fs.writeFileSync("work/" + key + ".raw", v);
fs.writeFileSync("examples.json", JSON.stringify(example, null, 2) + "\n");
console.log({ trials, steps, slots, width, events: trials * steps });
