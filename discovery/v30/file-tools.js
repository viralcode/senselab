// Local SVD retrieval over signature names and compressed documentation.
function standardIndex(meta) {
  const { docs, rank, vocab, idf } = meta;
  const decode = (s) =>
    new Int8Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
  const terms = decode(meta.terms),
    vectors = decode(meta.vectors);
  const idx = new Map(vocab.map((t, i) => [t, i]));
  const tokenize = (q) =>
    (q.toLowerCase().match(/[a-z]+/g) || []).filter(
      (t) => t.length > 1 && !meta.stop.includes(t),
    );
  const bags = docs.map(
    (d) => new Set(tokenize(d.name + " " + d.doc + " " + d.module)),
  );
  function search(q) {
    const words = [...new Set(tokenize(q))],
      x = new Float64Array(rank);
    let weight = 0;
    for (const t of words) {
      if (!idx.has(t)) continue;
      const i = idx.get(t);
      weight += idf[i];
      for (let j = 0; j < rank; j++) x[j] += terms[rank * i + j] * idf[i];
    }
    const norm = Math.hypot(...x) || 1;
    return docs
      .map((d, i) => {
        const overlap = words.reduce(
          (s, t) => s + (bags[i].has(t) ? idf[idx.get(t)] || 0 : 0),
          0,
        );
        const cosine =
          x.reduce((s, v, j) => s + v * vectors[rank * i + j], 0) /
          (norm * 127);
        const literal =
          q.toLowerCase().includes(d.module + "." + d.name) ||
          words.includes(d.name);
        return {
          entry: d,
          index: i,
          score: (literal ? 2 : 0) + overlap / (weight || 1) + 0.55 * cosine,
        };
      })
      .sort((a, b) => b.score - a.score);
  }
  return search;
}
function apiWrapper(moduleName, f) {
  if (
    !/^[a-zA-Z]\w*(?:\.[a-zA-Z]\w*)*$/.test(moduleName) ||
    f.args.includes(moduleName.split(".")[0])
  )
    throw Error("Use a simple module name and positional signature.");
  const args = f.args.join(", ");
  return (
    "import " +
    moduleName +
    "\n\ndef solve(" +
    args +
    "):\n    return " +
    moduleName +
    "." +
    f.name +
    "(" +
    args +
    ")\n"
  );
}
// Exporters wrap reviewed functions. No source is run by this module.
function standalone(code, format) {
  if (!/^def solve\(/m.test(code)) throw Error("Use a solve function.");
  if (format === "cli")
    return (
      code.trimEnd() +
      '\n\nif __name__ == "__main__":\n    import json, sys\n    args = json.load(sys.stdin)\n    if not isinstance(args, list):\n        raise ValueError("Expected a JSON array of arguments")\n    print(json.dumps(solve(*args), ensure_ascii=False))\n'
    );
  if (format === "class")
    return (
      code.trimEnd() +
      "\n\nclass Solution:\n    def __call__(self, *args):\n        return solve(*args)\n"
    );
  return code;
}
function rankSource(net, entries, query) {
  const { key, words } = net.embed(query);
  return entries
    .map((entry, index) => {
      const description = entry.name.replace(/_/g, " ") + " " + entry.doc;
      const target = net.embed(description.slice(0, 600));
      const semantic = target.key.reduce((s, v, i) => s + v * key[i], 0);
      const tokens = new Set(target.words);
      return {
        entry,
        index,
        score: semantic + words.reduce((s, w) => s + Number(tokens.has(w)), 0),
      };
    })
    .sort((a, b) => b.score - a.score);
}
function fileTools(net, el, download, onDraft, standard) {
  const search = standardIndex(standard);
  let text = "",
    moduleName = "",
    entries = [],
    generation = 0;
  const selected = () => entries[Number(el("symbols").value)];
  const status = (s, bad = false) => {
    el("contextStatus").className = "msg " + (bad ? "warn" : "");
    el("contextStatus").textContent = s;
  };
  async function analyze(file) {
    const r = await window.check30(null, [{ args: [] }], false, { file });
    if (r.error) throw Error(r.error);
    return r.fileResult;
  }
  el("symbols").onchange = () => {
    const entry = selected();
    if (!entry) return;
    el("call").disabled = !entry.simple && !entry.module;
    el("doc").textContent = entry.doc || "This function has no docstring.";
  };
  function list() {
    const select = el("symbols");
    select.replaceChildren();
    for (const { entry, index } of text
      ? rankSource(net, entries, el("query").value)
      : search(el("query").value)) {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent =
        (entry.module ? entry.module + "." : "") +
        entry.name +
        "(" +
        entry.args.join(", ") +
        ")" +
        (entry.module ? "" : " · line " + entry.line);
      select.append(option);
    }
    select.onchange();
  }
  el("query").oninput = list;
  el("standard").onclick = () => {
    generation++;
    el("source").value = "";
    entries = standard.docs;
    text = "";
    moduleName = "";
    el("query").value = el("request").value;
    status(
      entries.length +
        " standard library calls · ranked locally. Review the documentation before using a suggestion.",
    );
    el("matches").hidden = false;
    el("patch").hidden = true;
    list();
  };
  el("source").onchange = async () => {
    const file = el("source").files[0],
      id = ++generation;
    el("matches").hidden = true;
    text = "";
    entries = [];
    status("");
    if (!file) return;
    try {
      if (file.size > 524288 || !/\.pyi?$/i.test(file.name))
        throw Error("Use a .py or .pyi file up to 512 KiB.");
      status("Parsing functions and docstrings…");
      const content = new TextDecoder("utf-8", { fatal: true }).decode(
        await file.arrayBuffer(),
      );
      if (id !== generation) return;
      const result = await analyze({ text: content });
      if (id !== generation) return;
      text = content;
      entries = result;
      moduleName = file.name.replace(/\.pyi?$/i, "");
      status(
        entries.length +
          " functions indexed locally. Review the signature and documentation.",
      );
      el("matches").hidden = false;
      el("patch").hidden = false;
      list();
    } catch (e) {
      if (id === generation) status(e.message, true);
    }
  };
  el("call").onclick = () => {
    const f = selected();
    if (!f || (!f.module && !f.simple)) return;
    try {
      const name = f.module || moduleName;
      onDraft("Call " + name + "." + f.name, apiWrapper(name, f));
    } catch (e) {
      status(e.message, true);
    }
  };
  el("patch").onclick = async () => {
    const id = generation,
      revision = el("code").value;
    try {
      if (!selected()?.simple)
        return status("Select a simple positional function.", true);
      const patched = await analyze({
        text,
        index: Number(el("symbols").value),
        replacement: revision,
      });
      if (
        id !== generation ||
        el("patch").disabled ||
        el("code").value !== revision
      )
        return;
      download(moduleName + "-updated.py", patched);
      status(
        "Saved a syntax-checked copy. Review integration and run the project tests separately.",
      );
    } catch (e) {
      status(e.message, true);
    }
  };
}
if (typeof module !== "undefined")
  module.exports = { rankSource, standalone, standardIndex, apiWrapper };
