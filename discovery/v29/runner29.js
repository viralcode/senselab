(() => {
  "use strict";
  let active = false;
  // Cached blobs only contain public runtime assets, never user data.
  let assets;
  function runtime() {
    if (assets) return assets;
    const encoded = JSON.parse(
      document.getElementById("py-assets-29").textContent,
    );
    const blobs = {};
    for (const [key, raw] of Object.entries(encoded)) {
      const data = atob(raw),
        bytes = new Uint8Array(data.length);
      for (let i = 0; i < data.length; i++) bytes[i] = data.charCodeAt(i);
      const type = key.endsWith(".wasm")
        ? "application/wasm"
        : "application/octet-stream";
      blobs[key] = new Blob([bytes], { type });
    }
    assets = blobs;
    return blobs;
  }
  window.run29 = (source, args) => launch([source], args, false);
  window.try29 = async (sources, args, expected) => {
    const reply = await launch(sources, args, true, expected);
    return { index: -1, ...reply };
  };
  async function launch(sources, args, batch, expected) {
    if (active) return { error: "Wait for the current run to finish." };
    if (
      !Array.isArray(sources) ||
      sources.length > 23 ||
      sources.some(
        (source) => typeof source !== "string" || source.length > 5000,
      ) ||
      (!batch && !sources[0].trim()) ||
      !Array.isArray(args)
    )
      return {
        error: "Enter a small solve function and a JSON array of arguments.",
      };
    let worker, url, timer;
    active = true;
    try {
      if (batch && !sources.length) return { index: -1 };
      if (batch && JSON.stringify(expected).length > 20000)
        throw Error("Expected value too large.");
      const data = JSON.stringify(args);
      if (data.length > 8192)
        throw Error("The arguments are too large for this runner.");
      const assets = runtime();
      url = URL.createObjectURL(
        new Blob(
          [
            assets["runtime.js"],
            document.getElementById("py-worker-29").textContent,
          ],
          { type: "text/javascript" },
        ),
      );
      worker = new Worker(url);
      return await new Promise((resolve) => {
        timer = setTimeout(
          () =>
            resolve({
              error:
                "Python took too long to start. Use a recent desktop browser.",
            }),
          18000,
        );
        worker.onerror = (e) => {
          e.preventDefault();
          resolve({
            error:
              "Unable to start offline Python. " +
              (e.message || "Try a recent desktop browser."),
          });
        };
        worker.onmessage = ({ data }) => {
          if (data.ready) {
            clearTimeout(timer);
            timer = setTimeout(
              () =>
                resolve({
                  error:
                    "Stopped after 2 seconds. Check the loop or try smaller arguments.",
                }),
              2000,
            );
          } else resolve(data);
        };
        worker.postMessage({ sources, data, assets, batch, expected });
      });
    } catch (e) {
      return { error: String(e.message || e).slice(0, 240) };
    } finally {
      active = false;
      clearTimeout(timer);
      worker?.terminate();
      if (url) URL.revokeObjectURL(url);
    }
  }
})();
