let pipelineWorker;
function writeWorkflow(q) {
  const fresh = !pipelineWorker;
  if (fresh) {
    const blob = new Blob(
      [createTransformer.toString(), "\n", $("workflowWorker").textContent],
      { type: "text/javascript" },
    );
    const url = URL.createObjectURL(blob);
    try {
      pipelineWorker = new Worker(url);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => fail("Generation timed out. Try fewer steps."),
      150000,
    );
    const fail = (reason) => {
      clearTimeout(timer);
      pipelineWorker.terminate();
      pipelineWorker = null;
      reject(Error(reason));
    };
    pipelineWorker.onerror = () =>
      fail(
        "Unable to load the workflow writer. Open the downloaded HTML in Chrome.",
      );
    pipelineWorker.onmessage = ({ data: r }) => {
      if (r.progress) {
        $("go").textContent = "Step " + r.progress + " of " + r.total + "…";
        return;
      }
      clearTimeout(timer);
      if (r.error) {
        reject(Error(r.error));
        return;
      }
      if (!compatible(r.source)) {
        reject(Error("Workflows take one argument. Choose Infer or 1."));
        return;
      }
      resolve({ ...r, name: "workflow", reviewed: 1, syntax: true });
    };
    pipelineWorker.postMessage({
      prompt: q,
      payload: fresh ? $("workflowWeights").textContent : null,
    });
  });
}
