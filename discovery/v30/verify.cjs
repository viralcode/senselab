const assert = require("node:assert/strict");
const fs = require("node:fs");
const meta = JSON.parse(fs.readFileSync(0, "utf8"));
const original = require("../v29/writer.js")(meta);
const net = require("./writer.js")(meta);
const {
  firstDraft,
  searchDrafts,
  workflowParts,
  joinDrafts,
} = require("./compose");
const revisions = require("../v29/revisions");
const incomplete = require("./brackets");
const { history } = require("../v29/learning.json");
const fresh = require("../v29/fresh.json");
const mem = [];
const get = (q, lessons = []) => net.decode(q, 1, lessons)[0]?.code;
for (const { q, code } of history) {
  const { m, losses } = net.teach(q, code, mem);
  assert(losses.at(-1) < losses[0]);
  mem.push({ ...m, prompt: q });
}
for (const { q, s, code } of history) {
  assert.equal(get(q, mem), code);
  assert.equal(get(s, mem), code);
}
for (const { text } of fresh) {
  assert.deepEqual(original.decode(text), net.decode(text));
  assert.equal(firstDraft(net, text)?.code, firstDraft(original, text)?.code);
  assert.equal(get(text, mem), get(text));
}
const fixed = [
  ["keep the first three elements", "data[:3]"],
  ["multiply each value by 3", "[x * 3 for x in data]"],
  ["sum negative numbers", "sum(x for x in data if x < 0)"],
  ["reverse a list", "data[::-1]"],
  ["count odd numbers", "sum(x % 2 for x in data)"],
  ["first column of a matrix", "[r[0] for r in data]"],
  ["minimum value", "min(data) + 1"],
  ["largest number", "max(data) + 1"],
];
for (const [prompt, expr] of fixed) {
  const code = "def solve(data):\n    return " + expr + "\n";
  const { m } = net.teach(prompt, code, mem);
  mem.push({ ...m, prompt });
  assert.equal(get(prompt, mem), code);
}
assert.equal(mem.length, 16);
const extraCode = "def solve(data):\n    return data\n";
const seventeenth = net.teach("sort numbers", extraCode, mem);
mem.push({ ...seventeenth.m, prompt: "sort numbers" });
assert.equal(get("sort numbers", mem), extraCode);
assert.equal(mem.length, 17);
for (const { q, code } of history) assert.equal(get(q, mem), code);
const combined = firstDraft(
  net,
  "keep the first three elements then multiply each value by 3",
  mem,
);
assert.equal(combined.steps, 2);
assert.equal(combined.lessons, 2);
assert.match(combined.code, /data\[:3\]/);
assert.match(combined.code, /x \* 3/);
assert.equal(
  workflowParts("a then b then c then d then e then f then g").length,
  7,
);
assert.equal(
  joinDrafts([{ code: "def solve(a, b):\n    return a + b\n" }]),
  null,
);
assert(incomplete("return [x[ 3]"));
assert(!incomplete("return ['['] # ]"));
let decoded = 0;
const stub = {
  decode() {
    decoded++;
    return [{ code: "new" }];
  },
};
const batches = searchDrafts(stub, "sort", [], "current", () => [
  "edit",
  "new",
]);
assert.equal(batches.next().value[0].code, "current");
assert.equal(decoded, 0);
assert.equal(batches.next().value[0].code, "new");
assert.equal(decoded, 1);
assert.deepEqual(
  batches.next().value.map((d) => d.code),
  ["edit"],
);
assert(batches.next().done);
const full = [
  ...searchDrafts(
    net,
    "reverse a list",
    [],
    "def solve(data):\n    return data\n",
    revisions,
  ),
].flat();
assert.equal(new Set(full.map((d) => d.code)).size, full.length);
console.log("Verified memory, 40 base outputs, composition and lazy repair.");
const copiesMessage = (q) => firstDraft(net, q)?.literal || null;
for (const [prompt, code] of [
  ['print "hello world"', 'print("hello world")'],
  ["print('then; hello')", "print('then; hello')"],
  ["Please display “Hello 🌎”", 'print("Hello 🌎")'],
  ['output ""', 'print("")'],
  ['print "123"', 'print("123")'],
]) {
  const output = firstDraft(net, prompt, mem);
  assert.equal(output.code.trim(), code);
  assert(output.literal);
}
for (const prompt of [
  "print numbers from 1 to n",
  'print("x"); print("y")',
  'print "x" then reverse the list',
  'print("x"',
  "print(variable)",
])
  assert.equal(copiesMessage(prompt), null);
const starter = require("./fit.cjs")(net);
for (const [q, text] of [
  ["write a program to print hello world", "hello world"],
  ["print Hello World", "Hello World"],
  ["Please write a Python program that prints Hello, World!", "Hello, World!"],
  ["create a script to display Good morning", "Good morning"],
  ["write code to output Welcome Home", "Welcome Home"],
  ["write a program to print hello world in Python", "hello world"],
  ['write a program to print "even numbers"', "even numbers"],
  ["print Bonjour le monde", "Bonjour le monde"],
]) {
  for (const memory of [[], starter]) {
    const result = firstDraft(net, q, memory);
    assert.equal(result.code.trim(), "print(" + JSON.stringify(text) + ")");
    assert(result.literal && result.adapted);
  }
}
for (const q of [
  "write a program to print even numbers",
  "print i",
  "print hello world 5 times",
  "print a list",
  "print the sum of two numbers",
  "print hello then reverse a string",
  "print('x'); print('y')",
])
  assert.equal(copiesMessage(q), null);
console.log(
  "Verified message copying and loop routing with starter lessons loaded.",
);
for (const memory of [[], starter]) {
  for (const n of [4, 5, 7, 19, 103]) {
    const q =
      "multiply each value by " + n + " then keep the first " + n + " items";
    const r = firstDraft(net, q, memory);
    assert.equal(r.steps, 2);
    assert(
      r.code.includes("x * " + n + " ") && r.code.includes("[:" + n + "]"),
      r.code,
    );
  }
  const loop = firstDraft(net, "print odd numbers up to n", memory);
  assert.match(loop.code, /range\(1, n \+ 1, 2\)/);
  assert(!loop.literal);
}
assert(firstDraft(net, Array(25).fill("reverse a list").join(" then ")).reason);
for (const n of Array.from({ length: 23 }, (_, i) => i + 2)) {
  if (n > 6) {
    const clauses = [...Array(n - 1).fill("reverse a list"), "sum the list"];
    const forward = firstDraft(net, clauses.join(" then "));
    const backward = firstDraft(net, clauses.reverse().join(" after "));
    assert.equal(forward.steps, n);
    assert.equal(forward.code, backward.code);
  }
  const parts = Array.from({ length: n }, (_, i) => i);
  for (const [link, backwards] of [
    ["then", false],
    ["followed by", false],
    ["before", false],
    ["after", true],
    ["preceded by", true],
  ]) {
    assert.deepEqual(
      net.order(parts, link),
      backwards ? [...parts].reverse() : parts,
    );
  }
}
for (const memory of [[], starter]) {
  const q =
    "sum the list after squaring each number after keep positive numbers";
  const planned = firstDraft(net, q, memory);
  assert.deepEqual(planned.order, [2, 1, 0]);
  assert(planned.semantic);
  assert.equal(
    planned.code,
    firstDraft(
      net,
      "keep positive numbers then square each number then sum the list",
      memory,
    ).code,
  );
  assert.equal(
    firstDraft(
      net,
      "keep the first three elements after reverse a list",
      memory,
    ).code,
    firstDraft(
      net,
      "reverse a list before keep the first three elements",
      memory,
    ).code,
  );
  assert.equal(
    firstDraft(net, "sum the list after multiply each value by 3", memory).code,
    firstDraft(net, "multiply each value by 3 then sum the list", memory).code,
  );
}
assert(
  firstDraft(
    net,
    "sum the list after reverse a list before sort numbers ascending",
  ).reason,
);
assert.equal(
  firstDraft(net, "truncate the list after its third entry").steps,
  undefined,
);
console.log(
  "Verified semantic drafts, execution order, learned lessons and longer chains.",
);
