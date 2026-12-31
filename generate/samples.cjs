/* Reproducible, unedited continuation samples from a single seeded draw. */
const { makeModel, rng, sample } = require("./engine.js");
require("./checkpoint.js");
const model = makeModel(globalThis.senseCheckpoint);
delete globalThis.senseCheckpoint;
const table = [];
for (const prompt of [
  "When the light of the sun",
  "The wise man",
  "In the beginning",
  "Let us seek",
  "When the king returned",
  "What is the meaning of life",
  "He who loves his neighbor",
]) {
  const item = { prompt };
  for (const linked of [true, false]) {
    const st = model.state(prompt),
      rand = rng(17),
      words = [];
    for (let i = 0; i < 24; i++) {
      const { p, banned, share, base } = st.next(linked);
      const id = sample(p, st.ctx, 0.72, rand, banned);
      if (!i && linked)
        item.first = { word: model.vocab[id], p: p[id], base: base[id], memoryShare: share };
      st.feed(id);
      words.push(model.vocab[id]);
    }
    item[linked ? "linked" : "base"] = words.join(" ");
  }
  table.push(item);
}
console.log(JSON.stringify(table, null, 2));
