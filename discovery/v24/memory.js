// Store only user-approved test data and a score for a model route.
// A saved experience never bypasses generation, compilation or a user click.
const experiences = new Map();
const memoryKey = "senselab24.cases.v1";
function memoryId(q) {
  return JSON.stringify([mathMode ? "formula" : "python", q.trim()]);
}
function updateMemoryUI() {
  $("clearMemory").disabled = experiences.size === 0;
  $("memorySize").textContent = experiences.size + " saved";
}
function loadMemory() {
  try {
    for (const [key, row] of JSON.parse(
      localStorage.getItem(memoryKey) || "[]",
    ).slice(-30)) {
      if (
        typeof key === "string" &&
        typeof row.model === "string" &&
        Array.isArray(row.cases) &&
        row.cases.length > 0 &&
        row.cases.length <= 5 &&
        row.cases.every(
          (c) => Array.isArray(c.args) && c.expected !== undefined,
        )
      )
        experiences.set(key, row);
    }
  } catch {
    /* Some file viewers disable local storage. */
  }
  updateMemoryUI();
}
function persist() {
  updateMemoryUI();
  try {
    if (experiences.size)
      localStorage.setItem(memoryKey, JSON.stringify([...experiences]));
    else localStorage.removeItem(memoryKey);
    return true;
  } catch {
    return false;
  }
}
function restore(q) {
  const saved = experiences.get(memoryId(q));
  $("memoryNote").textContent = "";
  if (!saved || $("fields").hidden) return;
  extra.replaceChildren();
  $("args").value = JSON.stringify(saved.cases[0].args);
  $("expected").value = JSON.stringify(saved.cases[0].expected);
  for (const c of saved.cases.slice(1))
    addCase(JSON.stringify(c.args), JSON.stringify(c.expected));
  resetTest();
  $("memoryNote").textContent =
    "Restored your tests. Run them to verify this prediction.";
}
$("remember").onclick = () => {
  if (!verified) return;
  const key = memoryId($("prompt").value);
  experiences.delete(key);
  experiences.set(key, { cases: verified, model: activeModel });
  if (experiences.size > 30)
    experiences.delete(experiences.keys().next().value);
  $("memoryNote").textContent = persist()
    ? "Saved the tests on this browser."
    : "Saved for this tab only.";
  $("remember").disabled = true;
};
$("clearMemory").onclick = () => {
  experiences.clear();
  $("memoryNote").textContent = persist()
    ? "Saved tests cleared."
    : "Tab memory cleared. Browser storage is unavailable.";
};
