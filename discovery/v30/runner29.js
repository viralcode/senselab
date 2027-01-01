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
  window.check30 = async (batches, tests, repair, options = {}) => {
    if (active) return { error: "Wait for the current run to finish." };
    if (
      !tests.length ||
      tests.length > 5 ||
      [...tests, ...(options.holdout ? [options.holdout] : [])].some(
        (t) =>
          !Array.isArray(t.args) ||
          JSON.stringify(t.args).length > 8192 ||
          (t.want !== undefined && JSON.stringify(t.want).length > 20000),
      )
    )
      return { error: "Use up to five small tests with JSON argument arrays." };
    let worker, url, timer;
    active = true;
    try {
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
        let batch,
          count = 0;
        function sendNext() {
          try {
            batch = batches.next().value;
            if (!batch) return resolve({ index: -1, count });
            if (
              batch.length + count > 30 ||
              batch.some((r) => !r.code.trim() || r.code.length > 5000)
            )
              throw Error(
                "Use a short solve function and at most 30 candidates.",
              );
            worker.postMessage({
              sources: batch.map((r) => r.code),
              probes: batch.map((r) => r.probes || []),
            });
          } catch (e) {
            resolve({ error: e.message });
          }
        }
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
            sendNext();
          } else if (data.next) {
            count += batch.length;
            sendNext();
          } else if (data.index >= 0) {
            resolve({
              ...data,
              candidate: batch[data.index],
              count: count + data.index + 1,
            });
          } else resolve(data);
        };
        worker.postMessage({ assets, tests, repair, options });
      });
    } catch (e) {
      return { error: String(e.message || e).slice(0, 240) };
    } finally {
      active = false;
      clearTimeout(timer);
      worker?.terminate();
      if (url) URL.revokeObjectURL(url);
    }
  };
})();
