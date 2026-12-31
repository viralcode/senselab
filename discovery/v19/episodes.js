const fs = require("fs"),
  dir = __dirname + "/../work/v19/";
const g = require("./grammar.js")(),
  { probes, exclude } = require(dir + "exclude.json");
const banned = new Set(exclude.map((y) => y.join(","))),
  seen = new Set(),
  train = [];
let seed = 1902;
const rand = (n) => {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return Math.floor((seed / 4294967296) * n);
};
let held = 0;
for (const e of g.build()) {
  if (e.size > 2) continue;
  for (const peak of [false, true]) {
    const ys = probes.map((x) => g.execute(e, x, peak)),
      k = ys.join(",");
    if (banned.has(k)) {
      held++;
      continue;
    }
    if (seen.has(k) || ys.includes(null) || new Set(ys).size < 3) continue;
    seen.add(k);
    train.push({ e, peak });
  }
}
const count = 60000,
  m = 8,
  d = g.features([], 0).length,
  t = g.tags.length,
  width = d * m + t;
let data = new Float32Array(width * count);
for (let j = 0; j < count; j++) {
  const { e, peak } = train[rand(train.length)];
  const mask = e.mask | (peak ? 1 << 15 : 0);
  for (let i = 0; i < m; i++) {
    const xs = Array.from({ length: rand(6) + 3 }, () => rand(11) - 5),
      y = g.execute(e, xs, peak);
    if (y === null) {
      i--;
      continue;
    }
    data.set(g.features(xs, y), j * width + i * d);
  }
  data.set(
    g.tags.map((_, k) => +!!(mask & (1 << k))),
    j * width + d * m,
  );
}
const meta = {
  count,
  m,
  d,
  t,
  width,
  held,
  unique: train.length,
  tags: g.tags,
};
console.log(meta);
fs.writeFileSync(dir + "episodes.bin", Buffer.from(data.buffer));
fs.writeFileSync(dir + "meta.json", JSON.stringify(meta));
