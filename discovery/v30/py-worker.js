// One isolated worker per run or batch. The browser CSP restricts network
// requests. Bootstrap fetch only serves the bundled runtime's two resources.
function equal(a, b) {
  if (a === b) return true;
  if (
    !a ||
    !b ||
    typeof a !== "object" ||
    typeof b !== "object" ||
    Array.isArray(a) !== Array.isArray(b)
  )
    return false;
  const keys = Object.keys(a);
  return (
    keys.length === Object.keys(b).length &&
    keys.every(
      (k) => Object.prototype.hasOwnProperty.call(b, k) && equal(a[k], b[k]),
    )
  );
}
self.onmessage = async ({ data: { assets, tests, repair } }) => {
  try {
    const base = "https://offline.invalid/";
    self.fetch = async (target) => {
      for (const name of ["pyodide.asm.wasm", "python_stdlib.zip"]) {
        if (String(target) === base + name)
          return new Response(assets[name], {
            headers: { "Content-Type": assets[name].type },
          });
      }
      throw Error("Network disabled.");
    };
    const py = await loadPyodide({
      createPyodideModule,
      indexURL: base,
      packageBaseUrl: base,
      lockFileContents: JSON.parse(await assets["pyodide-lock.json"].text()),
      jsglobals: Object.create(null),
      stdin: () => undefined,
      stdout: () => {},
      stderr: () => {},
    });

    py.runPython(String.raw`
import ast, builtins, json, math, re, types

allowed_names = """
abs all any bin bool chr dict divmod enumerate filter float frozenset hex int
isinstance iter len list map max min next oct ord pow range reversed
round set slice sorted str sum tuple zip Exception ValueError TypeError
IndexError KeyError ZeroDivisionError ArithmeticError StopIteration
""".split()
methods = set("""
append clear copy count extend index insert pop remove reverse sort add discard
difference intersection union issubset issuperset isdisjoint symmetric_difference
update items keys values get setdefault popitem fromkeys capitalize casefold center
endswith expandtabs find isalnum isalpha isascii isdecimal isdigit islower
isnumeric isspace istitle isupper join ljust lower lstrip partition removeprefix
removesuffix replace rfind rindex rjust rpartition rsplit rstrip split splitlines
startswith strip swapcase title upper zfill bit_count bit_length group groups
start end span
""".split())
modules = {}
for module, names in [
    (math, [n for n in dir(math) if not n.startswith("_")]),
    (re, "match search fullmatch findall finditer split sub subn escape IGNORECASE I MULTILINE M DOTALL S".split()),
]:
    methods.update(names)
    modules[module.__name__] = types.SimpleNamespace(**{n:getattr(module,n) for n in names})

def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules:
        raise ValueError("Only math and re are available.")
    return modules[name]

log = []
def capture(*xs, sep=" ", end="\n"):
    line=sep.join(map(str,xs))+end
    if sum(map(len,log))+len(line)>4096:
        raise ValueError("Printed output is too long.")
    log.append(line)

def evaluate(source):
    tree=ast.parse(source)
    definitions = [item for item in tree.body if not isinstance(item, (ast.Import, ast.ImportFrom))]
    if len(definitions) != 1 or not isinstance(definitions[0], ast.FunctionDef) or definitions[0].name != "solve":
        raise ValueError("Use a single solve function with optional math or re imports.")
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal,ast.With,ast.Try,ast.TryStar,ast.Match)):
            raise ValueError("This statement is outside the local runner's supported subset.")
        if isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
            raise ValueError("Private names are disabled.")
        if isinstance(node, ast.Attribute) and (node.attr not in methods or not isinstance(node.ctx,ast.Load)):
            raise ValueError("Unsupported attribute " + node.attr)
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("_")):
            raise ValueError("Decorators and private functions are disabled.")
        if isinstance(node, ast.Import) and any(alias.name not in modules for alias in node.names):
            raise ValueError("Only math and re are available.")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in modules):
            raise ValueError("Only math and re are available.")
        if isinstance(node, ast.alias) and (node.name.startswith("_") or node.name=="*" or (node.asname or "").startswith("_")):
            raise ValueError("Unsupported import.")
    safe={n:getattr(builtins,n) for n in allowed_names}
    safe.update(print=capture,__import__=limited_import)
    env={"__builtins__":safe}
    exec(compile(tree,"draft","exec"),env)
    value=env["solve"](*json.loads(data))
    output=json.dumps(dict(value=value,log="".join(log).rstrip("\n"),stdout="".join(log)),allow_nan=False)
    if len(output)>20000:
        raise ValueError("Result is too large.")
    return output

def invoke(source):
    log.clear()
    try:
        return evaluate(source)
    except Exception as e:
        return json.dumps({"error":type(e).__name__ + ": " + str(e)[:220]})
`);
    self.onmessage = ({ data: { sources } }) => {
      try {
        for (const [index, source] of sources.entries()) {
          py.globals.set("source", source);
          let first,
            passed = true;
          for (const [i, test] of tests.entries()) {
            py.globals.set("data", JSON.stringify(test.args));
            const result = JSON.parse(py.runPython("invoke(source)"));
            if (!i) first = result;
            if (
              result.error ||
              (test.stdout !== undefined && test.stdout !== result.stdout) ||
              (test.want !== undefined && !equal(result.value, test.want))
            ) {
              if (!repair) {
                const detail =
                  result.error ||
                  (test.stdout !== undefined && test.stdout !== result.stdout
                    ? "Printed output differs from the requested sequence. Select Repair loop to regenerate it."
                    : "") ||
                  "Returned " +
                    JSON.stringify(result.value) +
                    " · expected " +
                    JSON.stringify(test.want);
                return self.postMessage({
                  error: "Test " + (i + 1) + " · " + detail,
                });
              }
              passed = false;
              break;
            }
          }
          if (passed) return self.postMessage({ index, ...first });
        }
        self.postMessage({ next: true });
      } catch (e) {
        self.postMessage({ error: String(e.message || e).slice(0, 360) });
      }
    };
    self.postMessage({ ready: true });
  } catch (e) {
    self.postMessage({ error: String(e.message || e).slice(0, 360) });
  }
};
