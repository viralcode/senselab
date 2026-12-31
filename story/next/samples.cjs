const { writer } = require("./generate.cjs"),
  fs = require("fs"),
  tests = require("../samples.json");
const queries = [
  "Mia had a green kite. Leo had a red kite. Mia gave her kite to Noah. Noah's kite was",
  "Kira had a yellow coat. Kira painted the coat blue. Kira's coat is",
  "Ben had a red ball. Ben gave the ball to Ann. Ann handed the ball to Max. Max's ball was",
  "Ava had a blue book. Jon had a green book. What color is Ava's book?",
];
const out = [];
for (let prompt of [...queries, ...tests.map((x) => x.prompt)]) {
  const on = writer.run(prompt, { seed: 17 }),
    off = queries.includes(prompt)
      ? writer.run(prompt, { seed: 17, facts: false })
      : null;
  out.push({
    prompt,
    on,
    off,
    original: tests.find((x) => x.prompt === prompt)?.linked[0].text,
  });
  console.log(prompt + on.text);
}
fs.writeFileSync("samples.json", JSON.stringify(out, null, 2) + "\n");
