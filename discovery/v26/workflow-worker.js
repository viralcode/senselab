// The worker receives weights and a prompt. It has no access to reference programs.
let decoder;
function normalize(step) {
  if (step.includes("@")) throw Error("Reserved character in prompt.");
  const part = step.trim().replace(/^,|,$/g, "").trim().replace(/\s+/g, " ");
  if (!part) throw Error("One instruction is empty.");
  const values = [];
  const text = part
    .replace(/(?<!\S)(-?\d+|[A-Za-z_.-])(?!\S)/g, (value, _, i) => {
      if (
        value.toLowerCase() === "a" &&
        i + 1 !== part.length &&
        !part
          .slice(i + 1)
          .toLowerCase()
          .startsWith(" from ")
      )
        return value;
      if (/^-?(?:0\d+)$|^-0$/.test(value))
        throw Error("Use plain integers without leading zeroes.");
      values.push(value);
      return "@1@";
    })
    .toLowerCase();
  if (values.length > 1 || text.length > 160)
    throw Error("Use one short instruction per step.");
  return [text, values[0] ?? null];
}
self.onmessage = ({ data }) => {
  try {
    if (!decoder) decoder = createTransformer(JSON.parse(data.payload));
    const parts = data.prompt.trim().split(/\s*(?:\bthen\b|;|\n+)\s*/i);
    if (parts.length < 2 || parts.length > 16)
      throw Error("Use 2 to 16 steps separated by then.");
    let source = "",
      worst = 1;
    const trace = [];
    for (const [i, part] of parts.entries()) {
      self.postMessage({ progress: i + 1, total: parts.length });
      const [text, value] = normalize(part);
      const chunk = decoder.write(text, "", value);
      if (
        chunk.worst < 0.4 ||
        !chunk.source ||
        chunk.trace.filter((t) => t.copy).length !== Number(value !== null)
      )
        throw Error(
          "Uncertain about step " + (i + 1) + ". Try shorter wording.",
        );
      if (
        value !== null &&
        !/^-?\d+$/.test(value) &&
        !chunk.source.includes('"' + value + '"')
      )
        throw Error("A number was expected in this step.");
      worst = Math.min(worst, chunk.worst);
      trace.push(...chunk.trace);
      source += chunk.source;
    }
    const lines = source.trimEnd().split("\n");
    if (
      lines.length !== parts.length + 1 ||
      !/^def \w+\(\w+\):$/.test(lines[0]) ||
      !lines.slice(1, -1).every((line) => /^    \w+ = /.test(line)) ||
      !/^    return /.test(lines.at(-1))
    )
      throw Error("Start with an input operation and finish with a result.");
    if (/(?:\/\/|%) 0\b/.test(source)) throw Error("Zero divisor.");
    self.postMessage({ source, trace, worst, clauses: parts.length });
  } catch (e) {
    self.postMessage({ error: e.message });
  }
};
