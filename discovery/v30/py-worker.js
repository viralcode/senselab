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
self.onmessage = async ({ data: { assets, tests, repair, options = {} } }) => {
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

forbid_sort=False
def evaluate(source):
    tree=ast.parse(source)
    if forbid_sort and any(
        isinstance(n,ast.Name) and n.id=="sorted" or
        isinstance(n,ast.Attribute) and n.attr=="sort" for n in ast.walk(tree)
    ):
        raise ValueError("This request excludes sorting. Remove sorted() and .sort().")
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

def file_task(request):
    # The supplied module and patch are parsed only. Never import or execute them.
    text=request["text"]
    if len(text)>524288:
        raise ValueError("Use a source file under 512 KiB.")
    tree=ast.parse(text)
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and not node.name.startswith("_")]
    if not functions or len(functions)>2000:
        raise ValueError("Use a file with 1 to 2000 public top-level functions.")
    def simple(f):
        a=f.args
        return not (a.kwonlyargs or a.kwarg or a.vararg or f.decorator_list)
    def names(f):
        return [a.arg for a in f.args.posonlyargs+f.args.args]
    if "replacement" not in request:
        return json.dumps([dict(name=f.name,args=names(f),simple=simple(f),line=f.lineno,doc=(ast.get_docstring(f) or '')[:600]) for f in functions])
    original=functions[request["index"]]
    solution=request["replacement"]
    defs=ast.parse(solution).body
    if len(defs)!=1 or not isinstance(defs[0],ast.FunctionDef) or defs[0].name!="solve" or not simple(defs[0]) or not simple(original):
        raise ValueError("Choose plain positional functions without imports or decorators.")
    args=names(original)
    if len(args)!=len(names(defs[0])) or "solve" in args:
        raise ValueError("Provide a solve function with matching positional parameters.")
    lines=text.splitlines(keepends=True)
    start=original.body[0]
    if ast.get_docstring(original) is not None and len(original.body)>1:
        start=original.body[1]
    if start.lineno<=max([original.lineno]+[a.end_lineno for a in original.args.args+original.args.posonlyargs]):
        raise ValueError("The target needs a multiline body.")
    before=lines[start.lineno-1]
    indent=before[:len(before)-len(before.lstrip())]
    if not indent or indent.strip() or not before.lstrip().encode()==before.encode()[start.col_offset:]:
        raise ValueError("Unsupported inline body.")
    if len([f for f in functions if f.name==original.name])!=1:
        raise ValueError("Duplicate definition. Choose another function.")
    if any(isinstance(n,ast.Constant) and isinstance(n.value,str) and n.end_lineno!=n.lineno for n in ast.walk(defs[0])):
        raise ValueError("Use a replacement without multiline string literals.")
    newline="\r\n" if "\r\n" in text else "\n"
    replacement="".join(indent+s+newline for s in solution.rstrip().splitlines())+indent+"return solve("+", ".join(args)+")"+newline
    result="".join(lines[:start.lineno-1])+replacement+"".join(lines[original.end_lineno:])
    compile(result,"updated","exec")
    return json.dumps(result)

def invoke(source):
    log.clear()
    try:
        return evaluate(source)
    except Exception as e:
        return json.dumps({"error":type(e).__name__ + ": " + str(e)[:220]})
`);
    if (options.file) {
      py.globals.set("request_text", JSON.stringify(options.file));
      return self.postMessage({
        fileResult: JSON.parse(
          py.runPython("file_task(json.loads(request_text))"),
        ),
      });
    }
    py.globals.set("forbid_sort", !!options.noSort);
    const cases = tests.concat(options.rankChecks || []);
    self.onmessage = ({ data: { sources, probes = [] } }) => {
      try {
        for (const [index, source] of sources.entries()) {
          py.globals.set("source", source);
          let first,
            passed = true;
          for (const [i, test] of cases.entries()) {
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
                  error:
                    (i < tests.length
                      ? "Test " + (i + 1)
                      : "Rank check for " +
                        JSON.stringify(test.args).slice(0, 100)) +
                    " · " +
                    detail,
                });
              }
              passed = false;
              break;
            }
          }
          if (passed) {
            // Freeze the first public-test winner before revealing any holdout.
            const extra = probes[index] || [];
            for (const [j, test] of [
              ...extra,
              ...(options.holdout ? [options.holdout] : []),
            ].entries()) {
              py.globals.set("data", JSON.stringify(test.args));
              const result = JSON.parse(py.runPython("invoke(source)"));
              if (result.error || !equal(result.value, test.want)) {
                const independent = j >= extra.length;
                const detail =
                  result.error ||
                  "got " +
                    JSON.stringify(result.value) +
                    " instead of " +
                    JSON.stringify(test.want);
                return self.postMessage({
                  index,
                  auditError:
                    (independent ? "Independent check" : "Cross-check") +
                    " failed · " +
                    detail,
                  independent,
                });
              }
            }
            return self.postMessage({ index, ...first, probes: extra.length });
          }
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
