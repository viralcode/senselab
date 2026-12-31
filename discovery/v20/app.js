(() => {
  const $ = (id) => document.getElementById(id);
  const nativePrompts = [
    ["2D search", "create a search for a 2d array"],
    ["All positions", "Find all positions of even numbers in a list"],
    ["Count in 3D", "Count negative numbers in a 3D array"],
    ["Sum of squares", "Get the sum of squares of odd integers in a 2D array"],
    ["Last zero", "Find the last zero in a cube"],
  ];
  const generalPrompts = [
    ["Merge intervals", "Write a function to merge overlapping intervals."],
    [
      "Word counts",
      "Count how often each word occurs in a string, ignoring punctuation.",
    ],
    ["Stack", "Write a Stack class with push, pop and peek."],
  ];
  let net,
    other,
    general = false,
    working = false,
    controller,
    source = "";
  function state(message) {
    $("status").textContent = message;
  }
  function hide() {
    $("error").textContent = "";
    $("result").hidden = $("error").hidden = true;
    source = "";
    $("copy").textContent = "Copy";
  }
  function enabled() {
    $("go").disabled = working ? !controller : !(general ? other : net);
    $("go").textContent = controller
      ? "Stop"
      : working
        ? "Please wait…"
        : "Write Python →";
    for (let id of ["native", "general", "weights", "prompt"])
      $(id).disabled = working;
    $("examples").hidden = working;
    $("save").disabled = $("copy").disabled = working || !source;
  }
  function showError(s) {
    $("error").textContent = s;
    $("error").hidden = false;
  }
  function select(g) {
    general = g;
    hide();
    $("native").setAttribute("aria-pressed", String(!g));
    $("general").setAttribute("aria-pressed", String(g));
    $("setup").hidden = !g || !!other;
    $("intro").textContent = g
      ? "Describe the Python function or program you want. This mode uses a separate pretrained language model."
      : "Describe a list or array operation. The local model writes the function one token at a time.";
    $("model").textContent = g
      ? "Qwen2.5-Coder 1.5B · GGUF"
      : "267,766 parameters · Built in";
    $("hint").textContent = g
      ? "Local generation · Up to 512 tokens"
      : "Lists, matrices and 3D arrays";
    $("examples").replaceChildren();
    for (const [name, q] of g ? generalPrompts : nativePrompts) {
      const button = document.createElement("button");
      button.textContent = name;
      button.onclick = () => {
        hide();
        $("prompt").value = q;
        if (!$("go").disabled) run();
      };
      $("examples").append(button);
    }
    state(
      g
        ? other
          ? "Qwen ready"
          : "Choose weights"
        : net
          ? "Local model ready"
          : "Loading weights",
    );
    enabled();
  }
  function paint(text) {
    const code = $("code");
    code.replaceChildren();
    for (let piece of text.match(/\b\w+\b|[^\w]+/g) || []) {
      const span = document.createElement("span");
      span.textContent = piece;
      if (
        /^(def|for|in|if|return|None|False|True|else|while|from|import|class|not|and|or|elif|break|continue)$/.test(
          piece,
        )
      )
        span.className = "key";
      if (/^\d+$/.test(piece)) span.className = "number";
      if (/^(range|enumerate|append|len|zip|sorted|str|print)$/.test(piece))
        span.className = "fun";
      code.append(span);
    }
    if (code.textContent !== text) code.textContent = text;
  }
  function supported(q) {
    // This is a scope check. It never generates, repairs or retrieves code.
    return (
      /\b(array|arrays|matrix|grid|list|lists|vector|cube|table|sequence)\b/i.test(
        q,
      ) &&
      /\b(find|look|search|count|contains?|sum|total|add|double|twice|check|test|true|how many|locate|return|index|indices|keep|collect|retain|extract|filter|every|last|all|is there|get)\b/i.test(
        q,
      ) &&
      !/\b(?:sort|sorted|binary|maximum|minimum|largest|smallest|path|recursive|recursion|graph|tree|nested dictionaries|diagonal|median|mean|average|descending|ascending|reverse|print|replace|remove|duplicates|unique|prime|factorial|numpy|javascript|not|except|without|instead|then|between|divisible|four|[4-9]d|multi[ -]?dimensional)\b/i.test(
        q,
      ) &&
      !/\b\d+\b/.test(q.replace(/\b[123][ -]?(?:d|dimensional)\b/gi, ""))
    );
  }
  function native(q) {
    if (!supported(q))
      throw Error(
        "SenseLab handles a single operation on a list, matrix or 3D array. Try one of the examples or switch to Qwen Coder for broader requests.",
      );
    const { source: s, trace } = net.generate(q);
    if (!s.trim()) throw Error("No code generated. Try rephrasing.");
    const loops = (s.match(/\bfor\b/g) || []).length;
    const depth =
      /\b(?:2[ -]?(?:d|dimensional)|two[ -]dimensional|nested|matrix|grid|table|list of lists|array of arrays)\b/i.test(
        q,
      )
        ? 2
        : /\b(?:3[ -]?(?:d|dimensional)|three[ -]dimensional|cube)\b/i.test(q)
          ? 3
          : 1;
    let warnings = [];
    if (depth !== loops)
      warnings.push(
        "The generated loop depth differs from the requested dimensions.",
      );
    if (trace.some((v) => v.p < 0.72))
      warnings.push("The model was uncertain about one or more tokens.");
    if ((s.match(/\(/g) || []).length !== (s.match(/\)/g) || []).length)
      warnings.push("Unbalanced parentheses.");
    if (!/^def /.test(s) || !/\breturn\b/.test(s))
      warnings.push("This function appears incomplete.");
    $("notice").textContent = warnings.length
      ? warnings.join(" ") + " Review the draft carefully."
      : "The model generated this draft locally. Check its behavior before use.";
    $("notice").className = warnings.length ? "small warn" : "small";
    $("tokens").hidden = false;
    $("pieces").replaceChildren();
    for (const v of trace) {
      const el = document.createElement("span");
      el.textContent = v.token.replaceAll("\n", "↵").replaceAll(" ", "·");
      el.title = "Token probability " + (100 * v.p).toFixed(2) + "%";
      $("pieces").append(el);
    }
    source = s;
    paint(s);
    $("meta").textContent =
      trace.length +
      " predictions including the end token · No function lookup";
  }
  async function qwen(q) {
    controller = new AbortController();
    enabled();
    $("tokens").hidden = true;
    $("notice").className = "small";
    $("notice").textContent =
      "Processing prompt locally. Desktop CPU generation may take several minutes.";
    const prompt =
      "<|im_start|>system\nWrite only valid, complete Python 3 code for the requested function. No markdown or explanation.<|im_end|>\n<|im_start|>user\n" +
      q.replaceAll("<|", "< |") +
      "<|im_end|>\n<|im_start|>assistant\n";
    let count = 0;
    if ((await other.tokenize(prompt, true)).length > 990)
      throw Error("Please shorten this prompt.");
    const raw = await other.createCompletion(prompt, {
      nPredict: 512,
      sampling: { temp: 0 },
      abortSignal: controller.signal,
      onNewToken: (_, piece, current) => {
        $("code").textContent = current;
        $("meta").textContent = ++count + " tokens · Generating locally";
      },
    });
    const fence = String.fromCharCode(96).repeat(3);
    source = raw.includes(fence)
      ? raw.split(fence)[1].replace(/^(?:python3?|py)?\s*/i, "")
      : raw;
    if (!source.trim()) throw Error("No code generated.");
    paint(source);
    $("meta").textContent = count + " tokens · Local inference";
    $("notice").textContent =
      controller.signal.aborted || count >= 512
        ? "Generation stopped. The code may be incomplete."
        : "Generated by the separate Qwen language model. Verify it before use.";
  }
  async function run() {
    if (working) {
      controller?.abort();
      return;
    }
    const q = $("prompt").value.trim();
    hide();
    if (!q) return showError("Enter a request.");
    working = true;
    enabled();
    $("author").textContent = general ? "Qwen2.5-Coder" : "SenseLab 20";
    $("result").hidden = false;
    $("code").textContent = "Generating…";
    $("meta").textContent = "";
    $("notice").textContent = "";
    $("tokens").hidden = true;
    await new Promise((r) => setTimeout(r, 24));
    try {
      if (general) await qwen(q);
      else native(q);
    } catch (e) {
      $("result").hidden = true;
      showError(e.message);
    } finally {
      working = false;
      controller = null;
      enabled();
    }
  }
  $("weights").onchange = async () => {
    const file = $("weights").files[0];
    if (!file) return;
    hide();
    working = true;
    enabled();
    state("Loading Qwen…");
    try {
      if (
        file.size !== 1117320768 ||
        (await file.slice(0, 4).text()) !== "GGUF"
      )
        throw Error("Select the linked Qwen2.5-Coder 1.5B Q4_K_M GGUF file.");
      if (!window.newCoder)
        throw Error(
          "This browser could not load the WebAssembly runtime. Open the downloaded HTML in a current desktop browser.",
        );
      const engine = window.newCoder();
      let timer;
      try {
        await Promise.race([
          engine.loadModel([file], { n_threads: 1, n_ctx: 1536, n_batch: 64 }),
          new Promise(
            (_, reject) =>
              (timer = setTimeout(
                () =>
                  reject(
                    Error(
                      "Model loading timed out. Try opening the file directly in desktop Chrome.",
                    ),
                  ),
                120000,
              )),
          ),
        ]);
      } finally {
        clearTimeout(timer);
      }
      other = engine;
      $("setup").hidden = true;
      state("Qwen ready");
    } catch (e) {
      state("Model unavailable");
      showError(e.message);
      $("weights").value = "";
    } finally {
      working = false;
      enabled();
    }
  };
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(source);
      $("copy").textContent = "Copied";
    } catch {
      let range = document.createRange();
      range.selectNodeContents($("code"));
      let sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      $("copy").textContent = "Use system copy";
    }
  };
  $("save").onclick = () => {
    const a = document.createElement("a");
    a.download = "generated.py";
    a.href = URL.createObjectURL(
      new Blob([source], { type: "text/plain;charset=utf-8" }),
    );
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };
  $("go").onclick = run;
  $("native").onclick = () => select(false);
  $("general").onclick = () => select(true);
  $("prompt").oninput = hide;
  $("prompt").onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!$("go").disabled) run();
    }
  };
  select(false);
  async function init() {
    const bytes = Uint8Array.from(atob($("modeldata").textContent), (c) =>
      c.charCodeAt(0),
    );
    $("modeldata").remove();
    net = makeWriter(
      await new Response(
        new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")),
      ).json(),
    );
    if (!general) select(false);
  }
  init().catch(() =>
    showError(
      "Open this file in an up-to-date browser with JavaScript enabled.",
    ),
  );
})();
