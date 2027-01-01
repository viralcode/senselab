(() => {
  const $ = (id) => document.getElementById(id);
  const tabs = [...document.querySelectorAll("#tabs28 button")];
  for (const tab of tabs)
    tab.onclick = () => {
      for (const b of tabs) {
        $(b.dataset.view).hidden = b !== tab;
        b.setAttribute("aria-pressed", String(b === tab));
      }
    };
  for (const [button, src] of [
    ["copy28", "src28"],
    ["copyRaw28", "code28"],
  ]) {
    $(button).onclick = async () => {
      try {
        await navigator.clipboard.writeText($(src).textContent);
        $(button).textContent = "Copied";
      } catch {
        $(button).textContent = "Select the code to copy";
      }
      setTimeout(() => ($(button).textContent = "Copy Python"), 1800);
    };
  }
  const key = "sense28:list:v1",
    empty = () => ({ history: [], delta: null });
  let mem = empty(),
    undo,
    ephemeral = false;
  try {
    const old = JSON.parse(localStorage.getItem(key));
    if (
      old &&
      Array.isArray(old.history) &&
      old.history.length <= 12 &&
      old.delta?.length === 21 &&
      old.delta.every((row) => row.length === 79 && row.every(Number.isFinite))
    )
      mem = old;
  } catch {
    ephemeral = true;
  }
  const lab = experienceLab(
    Lab28,
    JSON.parse($("weights28").textContent),
    finishSearch,
  );
  function status() {
    $("stored28").textContent =
      mem.history.length +
      " / 12 lessons · " +
      (ephemeral
        ? "storage unavailable, session only"
        : "local to this browser");
    $("undo28").disabled = !undo;
  }
  function save() {
    try {
      if (mem.delta) localStorage.setItem(key, JSON.stringify(mem));
      else localStorage.removeItem(key);
      ephemeral = false;
    } catch {
      ephemeral = true;
    }
    status();
  }
  status();
  let probe;
  let version = 0,
    pairs,
    result,
    verified = false;
  function clear() {
    version++;
    verified = false;
    $("found28").hidden = true;
    $("learn28").disabled = true;
    $("check28").disabled = false;
    $("verified28").textContent = $("out28").textContent = "";
  }
  $("undo28").onclick = () => {
    mem = undo;
    undo = null;
    save();
    clear();
  };
  $("reset28").onclick = () => {
    mem = empty();
    undo = null;
    save();
    clear();
    if (ephemeral)
      $("out28").textContent =
        "Could not verify removal from persistent storage.";
  };
  $("pairs28").oninput = clear;
  $("solve28").onclick = () => {
    clear();
    try {
      pairs = JSON.parse($("pairs28").value);
      result = lab.infer(pairs, mem.delta);
      if (!result.code)
        throw Error(
          "No matching rule up to four steps. Try simpler transformations or check the outputs.",
        );
      probe = challenge(Lab28, pairs, result.plan);
      $("probe28").hidden = !probe || pairs.length >= 12;
      $("answer28").value = "";
      $("probeText28").textContent =
        "What should happen for " + JSON.stringify(probe) + "?";
      $("found28").hidden = false;
      $("src28").textContent = result.code;
      $("out28").textContent =
        pairs.length +
        " examples matched in the list interpreter · " +
        result.total +
        " trials · " +
        result.repairs +
        " counterexamples used for repair" +
        (result.complete ? " · extended search" : "");
    } catch (e) {
      $("out28").textContent =
        e instanceof SyntaxError
          ? "Check the JSON brackets and commas."
          : e.message;
    }
  };
  $("refine28").onclick = () => {
    try {
      const extended = pairs.concat([[probe, JSON.parse($("answer28").value)]]);
      Lab28.check(extended);
      $("pairs28").value = JSON.stringify(extended);
      $("solve28").click();
    } catch (e) {
      $("verified28").textContent = "Enter an integer list like [1,2] or [].";
    }
  };
  $("check28").onclick = async () => {
    const rev = version;
    verified = false;
    $("learn28").disabled = true;
    $("check28").disabled = true;
    try {
      for (let [i, [xs, y]] of pairs.entries()) {
        $("verified28").textContent =
          "Running test " + (i + 1) + " of " + pairs.length;
        const res = await runLocal(result.code, [xs]);
        if (rev !== version) return;
        if (res.error || !Lab28.same(res.value, y))
          throw Error(res.error || "Output differs on test " + (i + 1));
      }
      verified = true;
      $("learn28").disabled = !result.plan.length;
      $("verified28").textContent =
        "Python passed " +
        pairs.length +
        " of " +
        pairs.length +
        " tests." +
        (result.plan.length ? "" : " Identity needs no new weights.");
    } catch (e) {
      if (rev === version) $("verified28").textContent = e.message;
    } finally {
      if (rev === version) $("check28").disabled = false;
    }
  };
  $("learn28").onclick = () => {
    if (!verified) return;
    try {
      const next = lab.learn(mem, pairs);
      undo = mem;
      mem = next;
      save();
      $("verified28").textContent =
        "Planner updated. Lesson loss " +
        mem.before.toFixed(4) +
        " → " +
        mem.after.toFixed(4) +
        ". Saved programs rechecked.";
    } catch (e) {
      $("verified28").textContent = e.message;
    }
    $("learn28").disabled = true;
    verified = false;
  };
  const decoders = {};
  let revision28 = 0;
  $("run28").onclick = async () => {
    const rev = ++revision28;
    $("run28").disabled = true;
    try {
      const args = JSON.parse($("args28").value);
      if (!Array.isArray(args)) throw Error("Use a JSON array of arguments.");
      const result = await runLocal($("code28").textContent, args);
      if (rev === revision28)
        $("runout28").textContent =
          result.error ||
          [
            result.log,
            result.script
              ? result.value
              : "Returned " + JSON.stringify(result.value),
          ]
            .filter(Boolean)
            .join("\n");
    } catch (e) {
      if (rev === revision28) $("runout28").textContent = e.message;
    } finally {
      $("run28").disabled = false;
    }
  };
  $("args28").oninput = () => {
    revision28++;
    $("runout28").textContent = "";
  };
  for (const id of ["query28", "prefix28", "model28"])
    $(id).oninput = () => {
      $("draft28").hidden = true;
      $("status28").textContent = "";
    };
  $("write28").onclick = async () => {
    $("write28").disabled = true;
    $("draft28").hidden = true;
    $("status28").textContent = "Predicting tokens…";
    await new Promise((r) => setTimeout(r, 25));
    try {
      revision28++;
      $("runout28").textContent = "";
      const chosen = $("model28").value;
      const decoder = (decoders[chosen] ??= createTransformer(
        JSON.parse($(chosen).textContent),
      ));
      let prompt = $("query28").value.trim(),
        prefix = $("prefix28").value;
      if (!prompt && !prefix) throw Error("Enter a prompt or a prefix.");
      const { source, finished } = decoder.complete(prompt, prefix);
      $("code28").textContent = source;
      $("draft28").hidden = !source;
      $("status28").textContent = !source
        ? "No code generated."
        : finished
          ? "Draft complete · untested"
          : "Incomplete prediction · untested";
    } catch (e) {
      $("status28").textContent = e.message;
    } finally {
      $("write28").disabled = false;
    }
  };
})();
