// Keep the old decoders, examples and parsers out of the test.
const { prompts, weights } = JSON.parse(require("fs").readFileSync(0, "utf8"));
const translate = require("./writer")({
  arrays: {},
  words: [],
  tokens: [],
  program: weights,
}).translate;
process.stdout.write(JSON.stringify(prompts.map(translate)));
