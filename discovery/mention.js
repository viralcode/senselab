"use strict";
function mentionInput(words) {
  const index = (s) => {
    let h = 86173;
    for (let j = 0; j < s.length; j++)
      h = Math.imul(h ^ s.charCodeAt(j), 16777619);
    return 1 + ((h >>> 0) % 8191);
  };
  let out = [];
  words.forEach((s, i) => {
    const t = s.toLowerCase();
    let shape = /^[A-Z]/.test(s)
      ? s == s.toUpperCase()
        ? "CAP"
        : "Title"
      : /^[0-9]/.test(s)
        ? "NUMBER"
        : /^[a-z]/.test(s)
          ? "lower"
          : "sym";
    out.push(
      index("w" + t),
      index("p" + t.slice(0, 3)),
      index("e" + t.slice(-3)),
      index(shape),
      index("position" + Math.min(i, 5)),
    );
  });
  return out;
}
if (typeof module !== "undefined") module.exports = mentionInput;
