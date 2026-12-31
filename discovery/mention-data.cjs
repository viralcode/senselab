const fs = require("fs"),
  build = require("./mention.js");
for (const s of ["learn", "blind"]) {
  const rows = require("./work/" + s + ".tokens.json");
  let x = new Uint16Array(rows.length * 36 * 5);
  rows.forEach((w, i) => x.set(build(w), 36 * 5 * i));
  fs.writeFileSync("work/" + s + ".mentions", Buffer.from(x.buffer));
}
