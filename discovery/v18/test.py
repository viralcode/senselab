"""Run Node inference and check only reviewed functions and exact, bounded wrappers."""

import ast, json, hashlib, random, subprocess, math, itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "work/v18"


def require(ok):
    if not ok:
        raise AssertionError(
            "Unexpected program. Review the training data before allowing code tests."
        )


programs = (ROOT / "programs.json").read_bytes()
require(
    hashlib.sha256(programs).hexdigest()
    == "77a281136b457143bc0b5bfcb10e47d738f8527dce2fd18ea76962f68186f4a4"
)
lessons = json.loads(programs)
subprocess.run(["node", str(ROOT / "bench.js")], cwd=ROOT, check=True)
cases = json.loads((W / "cases.json").read_text())
stats = cases["stats"]
expected = [
    True,
    True,
    7,
    10,
    5,
    "A Blue Sky",
    77,
    30,
    [[1, 2], [3, 4], [5]],
    8,
    [2, 3],
    2,
    [2, 5, 10],
    [1, 3],
    [5, 0, 2],
    [3],
    [1],
    720,
    [0, 1, 1, 2, 3, 5, 8, 13, 21, 34],
    [1, 2, 3],
    {"a": 2, "b": 1},
    6,
    True,
    4,
    (255, 136, 0),
    [2],
    {1: "a", 2: "b"},
    True,
    True,
    True,
    True,
    9,
    24,
    1,
    [8, 4],
    4.5,
    2,
    [1, 3],
    1,
    True,
    [(), (1,), (2,), (1, 2)],
    "baLesneS",
    "FF8800",
    "my-first-page",
    {"a": 3, "b": 2},
    {"b": 2, "a": 3},
    ["hello", "world"],
    [1, 3],
    [5, 8],
    [1, 2],
    [2, 3],
    "0b10111",
    "0xff",
    [(1, 3), (2, 4)],
    [2, 3, 4],
    [3, 1, 2],
    17.5,
    ["Hello", "world"],
    6.21371,
    16.09344,
    2,
    1,
    *[[1, 3, 5, 8]] * 5,
    (0, 1),
    True,
    [2, 4],
    [1, 3],
    [3],
    [-2],
    [1, 4, 9],
    [2, 4, 6],
    [1, 2, 3],
    [1, 2, 3],
    [3, 2, 1],
    6,
    3,
    1,
    3,
    5,
    2,
    13,
]
require(len(expected) == len(lessons) == len(cases["regen"]))
funcs = {}
known = {r["key"]: r for r in lessons}
for test, row, code in zip(expected, lessons, cases["regen"]):
    require(row["code"] == code)
    ns = {}
    exec(compile(code, "reviewed-" + row["key"], "exec"), ns)
    fn = ns[row["name"]]
    funcs[row["key"]] = fn
    args = ast.literal_eval("[" + row["example"] + "]")
    out = fn(*args)
    if row["key"] == "union":
        out = sorted(out)
    if type(out) == dict:
        require(list(out.items()) == list(test.items()))
    elif type(out) == float:
        require(math.isclose(out, test))
    elif out != test:
        raise AssertionError((row["key"], out, test))
stats["examples_executed"] = len(expected)
rng = random.Random(918)
lists = [[], [0], [2, 2, 2], [-1, 1, 0, 0]] + [
    [rng.randint(-25, 25) for _ in range(rng.randrange(1, 31))] for j in range(28)
]
count = 0
for v in lists:
    for key in [
        "quick-sort",
        "selection-sort",
        "bubble-sort",
        "merge-sort",
        "insertion-sort",
    ]:
        require(funcs[key](v.copy()) == sorted(v))
        count += 1
    for t in [0, 11, -100, 1, 25]:
        s = sorted(v)
        idx = funcs["binary-search"](s, t)
        require((idx is None and t not in s) or (idx is not None and s[idx] == t))
        require(funcs["linear-search"](v, t) == (v.index(t) if t in v else -1))
        pair = funcs["two-sum"](v, t)
        if pair is None:
            require(not any(a + b == t for a, b in itertools.combinations(v, 2)))
        else:
            a, b = pair
            require(a != b and v[a] + v[b] == t)
        count += 3
for n in range(501):
    require(funcs["prime-check"](n) == (n > 1 and all(n % k for k in range(2, n))))
    count += 1
stats["additional_checks"] = count


def operation(name, y):
    if name == "keep even numbers":
        return [n for n in y if not n % 2]
    if name == "keep odd numbers":
        return [n for n in y if n % 2]
    if name == "keep positive numbers":
        return [n for n in y if n > 0]
    if name == "keep negative numbers":
        return [n for n in y if n < 0]
    if name == "square them":
        return [n * n for n in y]
    if name == "double them":
        return [n + n for n in y]
    if name == "reverse":
        return list(reversed(y))
    if name == "remove duplicates":
        return [n for i, n in enumerate(y) if n not in y[:i]]
    if name == "sort ascending":
        return sorted(y)
    if name == "sort descending":
        return sorted(y)[::-1]
    if name == "absolute values":
        return [max(n, -n) for n in y]
    if name == "cumulative sum":
        return [sum(y[: i + 1]) for i in range(len(y))]
    if name == "sum them":
        return sum(y)
    if name == "count them":
        return len(y)
    if name == "sum of squares":
        return sum(n * n for n in y)
    raise ValueError(name)


total = passed = 0
whole = 0
for a, b, c, source, keys in cases["pipelines"]:
    total += len(lists)
    if source is None:
        continue
    defs = "\n".join(dict.fromkeys(known[k]["code"] for k in keys))
    expected_source = (
        defs
        + "\ndef transform(values):\n    result = list(values)\n"
        + "".join("    result = " + known[k]["name"] + "(result)\n" for k in keys)
        + "    return result\n"
    )
    require(source == expected_source and len(keys) == 3)
    ns = {}
    exec(compile(source, "pipeline", "exec"), ns)
    k = sum(
        ns["transform"](values.copy())
        == operation(c, operation(b, operation(a, values)))
        for values in lists
    )
    passed += k
    whole += int(k == len(lists))
stats.update(
    pipelines=len(cases["pipelines"]),
    all_cases_correct=whole,
    pipeline_checks=total,
    pipeline_passes=passed,
)
print(stats)
(ROOT / "report.json").write_text(
    json.dumps(dict(stats=stats, prompts=cases["checks"]), indent=2) + "\n"
)
