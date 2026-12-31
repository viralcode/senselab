const { writer } = require("./generate.cjs");
const fs = require("fs");
const prompts = [
  "Lily found a little bird with a broken wing.",
  "A mother went to the river to",
  "The king sent a messenger to",
  "He who speaks the truth",
  "When the sun rose over the mountains",
  "Why should we forgive our enemies",
  "What is the meaning of life",
  "Tom lost his favorite red ball in the park.",
];
const guard = !process.argv.includes("--unfiltered");
const out = [];
for (const prompt of prompts) {
  const linked = [17, 18].map((seed) => writer.run(prompt, { seed, guard }));
  const off = writer.run(prompt, { guard, linked: false, seed: 17 });
  const selected = linked[1].review.score > linked[0].review.score ? 1 : 0;
  out.push({ prompt, linked, off, selected });
  console.log(prompt + linked[selected].text);
}
fs.writeFileSync(
  guard ? "samples.json" : "unfiltered.json",
  JSON.stringify(out, null, 2) + "\n",
);
