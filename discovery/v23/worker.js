// Appended to the pinned MicroPython ES module by build.py.
self.onmessage = async ({ data: { source, wasm, args, drafts } }) => {
  const url = URL.createObjectURL(
    new Blob([Uint8Array.from(atob(wasm), (c) => c.charCodeAt(0))], {
      type: "application/wasm",
    }),
  );
  let output = [],
    size = 0;
  try {
    const py = await loadMicroPython({
      url,
      heapsize: 2 * 1024 * 1024,
      stdout: (line) => {
        size += line.length + 1;
        if (size <= 5000) output.push(line);
      },
    });
    // Validate all alternatives without executing their source.
    if (Array.isArray(drafts)) {
      const valid = drafts.map((text) => {
        try {
          py.globals.set("_draft", text);
          py.runPython("compile(_draft, 'draft', 'exec')");
          return true;
        } catch {
          return false;
        }
      });
      self.postMessage({ valid });
      return;
    }
    const match = source.match(/^def ([a-zA-Z_]\w*)\(/m);
    if (!match && args.length)
      throw Error("This script takes no function arguments.");
    py.runPython(source);
    if (match) {
      py.globals.set("_args_json", JSON.stringify(args));
      py.runPython(
        "import json\n_value = " +
          match[1] +
          "(*json.loads(_args_json))\n_result=json.dumps(_value)",
      );
      self.postMessage({
        value: JSON.parse(py.globals.get("_result")),
        log: output.join("\n"),
        called: match[1],
      });
    } else
      self.postMessage({
        value: output.join("\n") + (size > 5000 ? "\n[truncated]" : ""),
        script: true,
      });
  } catch (e) {
    self.postMessage({ error: String(e.message || e).slice(-330) });
  } finally {
    URL.revokeObjectURL(url);
  }
};
