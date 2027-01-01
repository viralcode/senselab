// Execution-gated associative memory. The model weights never include a user's
// code or tests. Each local decision head learns from one prompt plus contrasts.
function learnLibrary(net, library) {
  const records = new Map();
  const normalize = (q) => q.trim().replace(/\s+/g, " ");
  const dot = (x, y) => x.reduce((s, v, i) => s + v * y[i], 0);
  const unit = (x) => {
    const n = Math.sqrt(dot(x, x)) || 1;
    return x.map((v) => v / n);
  };
  function vector(q) {
    const { key, words } = net.embed(q);
    const hash = new Float64Array(128);
    for (const t of words) {
      let acc = 17;
      for (const c of t) acc = (acc * 31 + c.charCodeAt(0)) | 0;
      hash[acc & 127] += acc & 128 ? 1 : -1;
    }
    const semantic = new Float64Array(48);
    semantic.set(key);
    const base = unit(net.plan(q)?.key || Array(160).fill(0));
    return unit(
      Float64Array.from([
        ...semantic,
        ...unit(hash),
        ...base.map((x) => x * 0.6),
      ]),
    );
  }
  function pack(v) {
    const scale = Math.max(1e-8, ...v.map(Math.abs)) / 127;
    return { scale, bytes: Int8Array.from(v, (x) => Math.round(x / scale)) };
  }
  function unpack(p) {
    return Float64Array.from(p.bytes, (x) => x * p.scale);
  }
  function accept(row) {
    if (
      typeof row.prompt !== "string" ||
      !row.prompt.trim() ||
      row.prompt.length > 5000 ||
      row.key?.bytes?.length !== 336 ||
      row.head?.bytes?.length !== 336 ||
      (row.path
        ? !library.valid(row.path)
        : typeof row.code !== "string" || row.code.length > 4500)
    )
      return false;
    records.set(row.prompt, row);
    return true;
  }
  function code(row) {
    return row.path ? library.emit(row.path) : row.code;
  }
  function save(q, source, path, passed) {
    q = normalize(q);
    if (
      !passed ||
      !q ||
      q.length > 5000 ||
      !source.startsWith("def solve(") ||
      source.length > 4500
    )
      throw Error("Save a tested solve function with a short description.");
    const key = vector(q),
      head = new Float64Array(336);
    const stored = records.get(q);
    // Fit a small logistic readout against nearby, different verified programs.
    const contrasts = [...records.values()]
      .filter((r) => r.prompt !== q && code(r) !== source)
      .map((r) => unpack(r.key))
      .sort((a, b) => dot(key, b) - dot(key, a))
      .slice(0, 6);
    const adjust = (x, y) => {
      const delta = 0.6 * (y - 1 / (1 + Math.exp(1.6 - dot(head, x))));
      for (let j = 0; j < head.length; j++) head[j] += delta * x[j];
    };
    for (let epoch = 0; epoch < 24; epoch++) {
      for (const x of contrasts) adjust(x, 0);
      adjust(key, 1);
    }
    const row = {
      prompt: q,
      key: pack(key),
      head: pack(head),
      passed,
      updated: Date.now(),
      updates: (stored?.updates || 0) + 1,
    };
    if (library.valid(path) && source === library.emit(path))
      row.path = path.slice();
    else row.code = source;
    if (!accept(row)) throw Error("Could not save this solution.");
    return row;
  }
  function recall(q, exactOnly = false) {
    q = normalize(q);
    let winner = records.get(q);
    const exact = !!winner;
    if (!winner && !exactOnly && records.size) {
      const query = vector(q);
      let top = 0,
        second = 0;
      for (const row of records.values()) {
        if (!net.compatible(q, row)) continue;
        const similarity = dot(query, unpack(row.key));
        if (similarity < 0.84) continue;
        const score =
          similarity + 0.07 * Math.tanh(dot(query, unpack(row.head)) - 1.6);
        if (score > top) {
          second = top;
          top = score;
          winner = row;
        } else second = Math.max(second, score);
      }
      if (top < 0.88 || top - second < 0.07) return null;
    }
    return winner
      ? {
          code: code(winner),
          recalled: winner.prompt,
          exact,
          path: winner.path,
          lessons: 1,
        }
      : null;
  }
  // Compress repeated chains into reusable search actions. Only structured
  // operations are executable during induction, never saved Python text.
  function skills() {
    const paths = new Map();
    for (const { path } of records.values())
      if (path) {
        for (let i = 0; i < path.length; i++)
          for (let j = i + 2; j <= path.length; j++) {
            const sub = path.slice(i, j),
              id = sub.join("/");
            const old = paths.get(id) || { path: sub, uses: 0 };
            old.uses++;
            old.whole = old.whole || sub.length === path.length;
            paths.set(id, old);
          }
      }
    return [...paths.values()]
      .filter((r) => r.whole || r.uses >= 2)
      .sort(
        (a, b) => (b.path.length - 1) * b.uses - (a.path.length - 1) * a.uses,
      )
      .slice(0, 96);
  }
  return { records, accept, save, recall, skills };
}

// IndexedDB stores independent records. Existing v30 localStorage adapters
// remain readable. Private mode or a full disk can make lessons session-only.
function openExperienceDB() {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open("SenseLab30Verified", 1);
    r.onupgradeneeded = () =>
      r.result.createObjectStore("lessons", { keyPath: "prompt" });
    r.onerror = () => reject(r.error);
    r.onblocked = () => reject(Error("Storage blocked"));
    r.onsuccess = () => {
      const db = r.result;
      resolve(
        (op, arg) =>
          new Promise((yes, no) => {
            const tx = db.transaction(
              "lessons",
              op === "getAll" ? "readonly" : "readwrite",
            );
            const store = tx.objectStore("lessons");
            const req = arg === undefined ? store[op]() : store[op](arg);
            tx.oncomplete = () => yes(req.result);
            tx.onabort = () => no(tx.error);
          }),
      );
    };
  });
}
if (typeof module !== "undefined")
  module.exports = { learnLibrary, openExperienceDB };
