// A new Worker and new interpreter for every execution. Only model output
// enters this path. The test values are JSON data and never Python source.
async function runLocal(source, args) {
  if (
    !source ||
    source.length > 5000 ||
    /\b(import|open|eval|exec|compile|input|globals|locals|getattr|setattr|delattr|vars|breakpoint|help|exit|quit|memoryview|js|micropython)\b|__/.test(
      source,
    )
  )
    return {
      error:
        "Use desktop Python for this draft. The built-in runner handles small scripts and functions without imports or external access.",
    };
  return pythonJob({ source, args });
}

async function pythonJob(payload) {
  const code = atob(document.getElementById("workerCode").textContent);
  const blob = URL.createObjectURL(
    new Blob([Uint8Array.from(code, (c) => c.charCodeAt(0))], {
      type: "text/javascript",
    }),
  );
  const worker = new Worker(blob);
  try {
    return await new Promise((resolve) => {
      const timer = setTimeout(
        () =>
          resolve({
            error:
              "Stopped after 2.5 seconds. Check the loop or try a smaller input.",
          }),
        2500,
      );
      worker.onmessage = (e) => {
        clearTimeout(timer);
        resolve(e.data);
      };
      worker.onerror = (e) => {
        e.preventDefault();
        clearTimeout(timer);
        resolve({
          error:
            "The Python worker failed to load. Open the downloaded HTML in Chrome.",
        });
      };
      worker.postMessage({
        ...payload,
        wasm: document.getElementById("wasm").textContent,
      });
    });
  } finally {
    worker.terminate();
    URL.revokeObjectURL(blob);
  }
}
function sameValue(a, b) {
  if (a === b) return true;
  if (
    !a ||
    !b ||
    typeof a !== "object" ||
    typeof b !== "object" ||
    Array.isArray(a) !== Array.isArray(b)
  )
    return false;
  return (
    Object.keys(a).length === Object.keys(b).length &&
    Object.keys(a).every((k) => Object.hasOwn(b, k) && sameValue(a[k], b[k]))
  );
}
