// Post-generation evidence only. The writer cannot query this index or
// recover a program from its contents. Comparisons keep whitespace intact.
function outputAudit() {
  let tables;
  function find(table, raw) {
    const key = String.fromCharCode(...new Uint8Array(raw).subarray(0, 12));
    let lo = 0,
      hi = table.length / 12;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      const item = table.slice(12 * m, 12 * m + 12);
      if (item === key) return true;
      if (item < key) lo = m + 1;
      else hi = m;
    }
    return false;
  }
  return async (code) => {
    const digest = (s) =>
      globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(s));
    if (!tables) {
      const payload = JSON.parse(
        document.getElementById("fingerprints29").textContent,
      );
      tables = {
        count: payload.count,
        exact: atob(payload.exact),
        masked: atob(payload.masked),
      };
    }
    if (find(tables.exact, await digest(code)))
      return "Exact match to a translator training program.";
    if (find(tables.masked, await digest(code.replace(/\d+/g, "#"))))
      return "Matches a translator training program when numbers are ignored.";
    return (
      "No match among " +
      tables.count.toLocaleString("en-US") +
      " translator training programs, even ignoring numbers. This does not establish a new algorithm."
    );
  };
}
