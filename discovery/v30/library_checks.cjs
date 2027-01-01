const assert = require("node:assert/strict");
const vm = require("node:vm");
const algebra = require("./induction")();
const { learnLibrary } = require("./experience");
const { firstDraft } = require("./compose");
const meta = JSON.parse(require("node:fs").readFileSync(0));
const net = require("./writer")(meta),
  memory = (net.library = learnLibrary(net, algebra));
const paths = [
  ["abs", "sort"],
  ["positive", "square", "sum"],
  ["nonzero", "unique", "sort"],
  ["words", "lowercase", "hyphenate"],
  ["words", "words.reverse", "join"],
  ["clean", "nonempty", "lowercase"],
  ["unique", "length"],
];
for (const path of paths) {
  const js = algebra.emit(path, "js");
  const ctx = {};
  vm.runInNewContext(js, ctx, { timeout: 500 });
  for (const { args, want } of algebra.crossChecks(path))
    assert.equal(JSON.stringify(ctx.solve(...args)), JSON.stringify(want));
}
assert.throws(() => memory.save("bad", "def solve(x):\n    return x", null, 0));
for (let i = 0; i < 48; i++) {
  const q = "use score convention " + i;
  const code = "def solve(data):\n    return sum(data) + " + i + "\n";
  memory.save(q, code, null, 4);
}
assert.equal(memory.records.size, 48);
const restored = learnLibrary(net, algebra);
for (const row of structuredClone([...memory.records.values()]))
  assert(restored.accept(row));
net.library = restored;
for (let i = 0; i < 48; i++)
  assert.equal(
    firstDraft(net, "use score convention " + i).code,
    "def solve(data):\n    return sum(data) + " + i + "\n",
  );
assert(!restored.recall("use score convention 48"));
const q = "Sort distinct magnitudes",
  path = ["abs", "unique", "sort"];
restored.save(q, algebra.emit(path), path, 4);
assert.equal(
  restored.recall("Please sort distinct magnitudes").code,
  algebra.emit(path),
);
assert(!restored.recall("Do not sort distinct magnitudes"));
assert(!restored.recall("Sort distinct magnitudes descending"));
assert(firstDraft(net, q + " then sum the list").code.includes("step0(data)"));
const corpus = require("./stdlib.json"),
  files = require("./file-tools"),
  search = files.standardIndex(corpus);
for (const f of corpus.docs)
  assert(
    files
      .apiWrapper(f.module, f)
      .includes("return " + f.module + "." + f.name + "("),
  );
for (const [q, want] of [
  ["square root", "math.sqrt"],
  ["remove indentation from text", "textwrap.dedent"],
  ["escape html special characters", "html.escape"],
  ["number of days in a month", "calendar.monthrange"],
]) {
  const f = search(q)[0].entry;
  assert.equal(f.module + "." + f.name, want);
}
console.log(
  "Verified 48 restored solutions, transfer, contrast checks, JS parity and API discovery.",
);
const synthesize = require("./constraints").synthesize;
const nums = [0, 1, 2].map((x) => ({ args: [x], want: x }));
const contrast = require("./constraints").contrastSynthesis(nums);
assert.equal(contrast.code, synthesize(nums));
assert.deepEqual(contrast.args, [-1]);
assert.notEqual(contrast.first, contrast.second);
const lists = [[1], [1, 2], [1, 2, 3]].map((x) => ({ args: [x], want: x }));
const primary = algebra.discover(lists);
const ambiguous = algebra.discover(lists, [], 4, 4500, primary.path);
assert.equal(ambiguous.code, primary.code);
assert.notDeepEqual(ambiguous.first, ambiguous.second);
console.log("Found distinct, unobserved test inputs for two ambiguous tasks.");
