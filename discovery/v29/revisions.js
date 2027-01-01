// A limited set of transparent one-edit repairs. These never read example values.
function revisions(code) {
  const alternatives = new Set();
  function add(c) {
    if (c !== code) alternatives.add(c);
  }
  const flips = {
    min: "max",
    max: "min",
    all: "any",
    any: "all",
    sum: "len",
    len: "sum",
    tuple: "list",
    list: "tuple",
    "==": "!=",
    "!=": "==",
    ">": "<",
    "<": ">",
    ">=": "<=",
    "<=": ">=",
    "+": "-",
    "-": "+",
    "*": "+",
  };
  const body = /^( +)return (.+)$/gm;
  for (const m of code.matchAll(body)) {
    const start = code.slice(0, m.index) + m[1] + "return ",
      end = code.slice(m.index + m[0].length);
    const expr = m[2];
    for (const wrapper of [
      "tuple",
      "list",
      "sorted",
      "set",
      "len",
      "sum",
      "abs",
      "bool",
      "int",
      "str",
      "max",
      "min",
    ]) {
      add(start + wrapper + "(" + expr + ")" + end);
    }
    add(start + "not (" + expr + ")" + end);
    add(start + "(" + expr + ")[::-1]" + end);
  }
  const edits = [];
  const args = /^def solve\((\w+), (\w+)\):/.exec(code);
  if (args)
    edits.push(
      "def solve(" +
        args[2] +
        ", " +
        args[1] +
        "):" +
        code.slice(args[0].length),
    );
  for (const m of code.matchAll(
    /\b(?:min|max|any|all|sum|len|list|tuple)\b(?=\()|==|!=|>=|<=|[<>+*-]/g,
  )) {
    edits.push(
      code.slice(0, m.index) + flips[m[0]] + code.slice(m.index + m[0].length),
    );
  }
  return Array.from(
    new Set([...edits.slice(0, 4), ...alternatives, ...edits]),
  ).slice(0, 18);
}
if (typeof module !== "undefined") module.exports = revisions;
