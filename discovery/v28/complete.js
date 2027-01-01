// Injected inside createTransformer, reusing the causal cache and byte codec.
function complete(prompt, prefix = "") {
  const seq = [1, ...encode(prompt), 2, ...encode(prefix)];
  if (seq.length > 160)
    throw Error("Shorten the prompt and prefix to 160 tokens combined.");
  const cache = Array.from({ length: layers }, () => []);
  for (let i = 0; i < seq.length - 1; i++) next(seq[i], i, cache, false);
  let id = seq.at(-1),
    raw = [],
    finished = false;
  for (let t = seq.length - 1; t < 255; t++) {
    const p = next(id, t, cache, true);
    id = p.indexOf(Math.max(...p));
    if (id === 3) {
      finished = true;
      break;
    }
    if (id < 8) break;
    if (id < 264) raw.push(id - 8);
    else raw.push(...bytes.encode(meta.words[id]));
  }
  return {
    source: prefix + new TextDecoder().decode(new Uint8Array(raw)),
    finished,
  };
}
return { write, encode, complete };
