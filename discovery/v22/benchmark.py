"""Text-only MBPP comparison for the actual browser builds. Linux CPU only."""

import argparse
import ast
import ctypes as ct
import json
import os
import re
import resource
import signal
from collections import Counter
from importlib import import_module
from pathlib import Path

from playwright.sync_api import sync_playwright

from shared import R
from tasks import rows


def predict(html, prompts):
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = b.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(Path(html).resolve().as_uri())
        page.locator("#go:enabled").wait_for(timeout=15000)
        results = []
        for i in range(0, len(prompts), 25):
            results += page.evaluate(
                """async qs=>{
            let get=id=>document.getElementById(id),res=[];
            for(let q of qs){
              get('prompt').value=q;get('prompt').dispatchEvent(new Event('input'));get('go').click();
              while(get('go').disabled)await new Promise(r=>setTimeout(r,5));
              res.push(get('result').hidden?'':get('code').textContent)
            }
            return res}""",
                prompts[i : i + 25],
            )
        b.close()
        if errors:
            raise RuntimeError(errors[:2])
    return results


def preload():
    # Load supported standard modules before the child loses filesystem access.
    modules = (
        "math",
        "re",
        "itertools",
        "functools",
        "statistics",
        "collections",
        "operator",
        "heapq",
        "bisect",
        "string",
        "fractions",
        "decimal",
        "array",
        "random",
        "typing",
        "calendar",
        "cmath",
    )
    for name in modules:
        import_module(name)
    lib = ct.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_rule_add.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint]
    lib.seccomp_load.argtypes = [ct.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    return lib


def restrict(lib):
    # No network, filesystem, process creation, or inherited sockets/stdio.
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)
    signal.setitimer(signal.ITIMER_REAL, 0.22)
    os.closerange(0, 65536)
    ctx = lib.seccomp_init(0)
    if not ctx:
        os._exit(90)
    allowed = (
        "exit",
        "exit_group",
        "brk",
        "mmap",
        "munmap",
        "mremap",
        "mprotect",
        "futex",
        "clock_gettime",
        "rt_sigreturn",
        "rt_sigprocmask",
        "madvise",
        "getrandom",
    )
    for name in allowed:
        if lib.seccomp_rule_add(
            ctx, 0x7FFF0000, lib.seccomp_syscall_resolve_name(name.encode()), 0
        ):
            os._exit(90)
    if lib.seccomp_load(ctx):
        os._exit(90)


def execute(lib, source, task):
    if not source:
        return "abstained"
    try:
        tree = ast.parse(source)
        code = compile(tree, "draft", "exec")
    except (SyntaxError, TypeError, ValueError):
        return "syntax"
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not names:
        return "no_function"
    tests = task["test_list"]
    # Match only the public calling convention by binding an alias. Do not
    # change the algorithm, arguments, tests or expected outputs.
    calls = re.findall(r"\b([A-Za-z_]\w*)\s*\(", tests[0])
    skip = {
        "assert",
        "int",
        "len",
        "list",
        "set",
        "dict",
        "round",
        "abs",
        "sorted",
        "tuple",
        "str",
        "float",
        "sum",
        "all",
        "any",
        "min",
        "max",
        "math",
        "isclose",
        "bool",
    }
    entry = next((n for n in calls if n not in skip), None)
    if not entry:
        return "test_interface"
    extra = task["test_setup_code"] + "\n" + "\n".join(tests)
    if re.search(
        r"\b(?:exec|open|eval|compile|input|globals|locals|getattr|setattr|os|sys|socket|subprocess|pickle|ctypes|pathlib)\b|__",
        source + "\n" + extra,
    ):
        return "restricted"
    try:
        # Keep test assertions active even in an optimized Python process.
        checks = compile(extra, "checks", "exec", optimize=0)
    except (SyntaxError, TypeError, ValueError):
        return "test_interface"
    pid = os.fork()
    if pid == 0:
        try:
            restrict(lib)
            namespace = {}
            exec(code, namespace)  # noqa: S102 - isolated child after restrict()
            if entry not in names:
                namespace[entry] = namespace[names[0]]
            exec(checks, namespace)  # noqa: S102 - isolated child after restrict()
            os._exit(0)
        except AssertionError:
            os._exit(1)
        except BaseException:  # noqa: BLE001 - the child must never resume the parent loop
            os._exit(2)
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if status == 90:
        raise RuntimeError("seccomp unavailable")
    return {0: "pass", 1: "assertion", 2: "runtime"}.get(status, "terminated")


def run(path, versions):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    dataset = [x for x in rows(path) if 11 <= x["task_id"] <= 510]
    assert len(dataset) == 500

    lib = preload()
    assert (
        execute(
            lib,
            "def plus(x):\n    return x+1",
            {"test_list": ["assert solve(1)==2"], "test_setup_code": ""},
        )
        == "pass"
    )
    assert (
        execute(
            lib,
            "def plus(x):\n    return x+1",
            {"test_list": ["assert solve(1)==3"], "test_setup_code": ""},
        )
        == "assertion"
    )
    report = {}
    for html in versions:
        print("Generating", html, flush=True)
        outputs = predict(html, [r["text"] for r in dataset])
        assert len(outputs) == 500
        result = {
            r["task_id"]: execute(lib, out, r) for r, out in zip(dataset, outputs)
        }
        totals = dict(Counter(result.values()))
        print(Path(html).name, totals, flush=True)
        report[Path(html).name] = {"totals": totals, "by_task": result}
    (R / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("versions", type=Path, nargs="+")
    options = parser.parse_args()
    run(options.dataset, options.versions)
