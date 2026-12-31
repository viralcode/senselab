#!/usr/bin/env node
const { makeModel, rng, sample } = require("./engine.js");
const a = process.argv.slice(2);
function number(flag, fallback, min, max) {
  const k = a.indexOf(flag);
  if (k < 0) return fallback;
  const v = Number(a[k + 1]);
  if (!Number.isFinite(v) || v < min || v > max) throw Error("Invalid " + flag);
  return v;
}
if (!a.length || a[0] === "--help") {
  console.log(
    'node generate.cjs "Let us seek" [--words 28] [--temperature 0.72] [--seed 17] [--no-memory] [--trace]',
  );
  process.exit();
}
require("./checkpoint.js");
const model = makeModel(globalThis.senseCheckpoint);
delete globalThis.senseCheckpoint;
const prompt = a[0],
  state = model.state(prompt),
  memory = !a.includes("--no-memory");
const temp = number("--temperature", 0.72, 0, 1.5),
  rand = rng(number("--seed", 17, 0, 4294967295)),
  words = number("--words", 28, 1, 100);
if (state.unknown) console.error(state.unknown + " prompt word(s) mapped to <unk>.");
const result = [];
for (let i = 0; i < words; i++) {
  const { p, base, peers, share, banned } = state.next(memory),
    id = sample(p, state.ctx, temp, rand, banned);
  if (a.includes("--trace"))
    console.error(
      JSON.stringify({
        word: model.vocab[id],
        base: base[id],
        probability: p[id],
        share,
        rows: peers.map((n) => n.row),
      }),
    );
  result.push(model.vocab[id]);
  state.feed(id);
}
console.log(prompt + " " + result.join(" "));
