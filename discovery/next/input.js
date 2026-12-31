"use strict";
function spanInput(words) {
  function id(s) {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++)
      h = Math.imul(h ^ s.charCodeAt(i), 16777619);
    return ((h >>> 0) % 16383) + 1;
  }
  return words.map((w, i) => {
    const s = w.toLowerCase(),
      shape = w
        .replace(/\p{Lu}/gu, "X")
        .replace(/\p{Ll}/gu, "x")
        .replace(/\p{N}/gu, "0");
    return [
      "w" + s,
      "a" + s.slice(0, 3),
      "z" + s.slice(-3),
      "s" + shape.replace(/(.)\1+/gu, "$1"),
      "c" + shape[0],
      "l" + Math.min(9, w.length),
      "i" + Math.min(6, i),
      "e" + Math.min(4, words.length - i),
    ].map(id);
  });
}
if (typeof module !== "undefined") module.exports = spanInput;
if (typeof require !== "undefined" && require.main === module) {
  for (let split of ["learn", "blind"]) {
    const rows = require("../work/" + split + ".tokens.json"),
      x = new Uint16Array(rows.length * 36 * 8);
    rows.forEach((r, i) => x.set(spanInput(r).flat(), i * 36 * 8));
    require("fs").writeFileSync(
      "work/" + split + ".span",
      Buffer.from(x.buffer),
    );
  }
}
