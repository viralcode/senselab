const fs = require("fs"),
  router = require("./route.js"),
  meta = require("./work/meta.json");
const load = (name) =>
  new Uint16Array(fs.readFileSync("work/" + name + ".raw").buffer);
const train = load("train"),
  valid = load("valid"),
  n = train.length / 257;
const keys = new Uint16Array(n * 4),
  futures = new Uint16Array(n * 6);
const { topics } = router(meta, [], []);
for (let r = 0; r < n; r++) {
  const i = 257 * r;
  keys.set(topics(train, i, i + 48, 4), 4 * r);
  futures.set(topics(train, i + 48, i + 176, 6), 6 * r);
}
const { route } = router(meta, keys, futures);
const save = (k, a) => fs.writeFileSync("work/" + k + ".raw", a);
save("keys", keys);
save("futures", futures);
for (const [label, data, cut] of [
  ["short", train, 20],
  ["full", train, 48],
  ["dev", valid, 20],
  ["test", valid, 48],
]) {
  const m = data.length / 257,
    Q = new Uint16Array(4 * m),
    R = new Uint32Array(8 * m),
    X = new Float32Array(32 * m),
    Z = new Float32Array(32 * m),
    Y = new Uint16Array(8 * m);
  for (let r = 0; r < m; r++) {
    const i = 257 * r;
    Q.set(topics(data, i, i + cut, 4), 4 * r);
    const { best, feats, h } = route(
      Q.subarray(4 * r, 4 * r + 4),
      data === train ? r : -1,
    );
    if (best[7] < 0 || (data === train && best.includes(r)))
      throw Error("invalid route");
    R.set(best, 8 * r);
    X.set(feats, 32 * r);
    Z.set(h, 32 * r);
    Y.set(topics(data, i + cut, i + cut + 128, 8), 8 * r);
  }
  for (const [name, a] of Object.entries({ Q, R, X, Z, Y }))
    save(label + name, a);
  console.log(label, m, "distinct retrieved", new Set(R).size);
}
