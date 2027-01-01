// Build optional local adapters from two short corrections. No workflow targets.
function fit(net) {
  const lessons = [];
  for (const [prompt, expr] of [
    ["multiply each value by 3", "[x * 3 for x in data]"],
    ["keep the first three elements", "data[:3]"],
  ]) {
    const code = "def solve(data):\n    return " + expr + "\n";
    const { m } = net.teach(prompt, code, lessons);
    lessons.push({ ...m, prompt });
    if (net.decode(prompt, 1, lessons)[0]?.code !== code)
      throw Error("Correction failed");
  }
  return lessons;
}
if (require.main === module) {
  const meta = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
  const lessons = fit(require("./writer.js")(meta));
  console.log(
    JSON.stringify(
      lessons.map((m) => ({
        ...m,
        delta: Buffer.from(m.delta.buffer).toString("base64"),
      })),
    ),
  );
}
module.exports = fit;
