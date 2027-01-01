// Lightweight warning for the writer's short drafts, not a Python parser.
function incompleteDraft(code) {
  const pairs = { "(": ")", "[": "]", "{": "}" };
  const stack = [];
  let quote = "",
    comment = false;
  for (let i = 0; i < code.length; i++) {
    const c = code[i];
    if (comment) {
      if (c === "\n") comment = false;
    } else if (quote) {
      if (c === "\\") i++;
      else if (code.startsWith(quote, i)) {
        i += quote.length - 1;
        quote = "";
      }
    } else if (c === "#") comment = true;
    else if (c === '"' || c === "'") {
      quote = code.startsWith(c.repeat(3), i) ? c.repeat(3) : c;
      i += quote.length - 1;
    } else if (Object.hasOwn(pairs, c)) stack.push(pairs[c]);
    else if (")]}".includes(c) && stack.pop() !== c) return true;
  }
  return !!quote || stack.length > 0;
}
if (typeof module !== "undefined") module.exports = incompleteDraft;
