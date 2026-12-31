"""Offline browser tests. Execute selected reviewed exact matches only."""

from data import R, loop_code, fill, HOLD, loop_examples
from everyday import entries
from chains import chain_source, HELD, chain_pairs
from array_corpus import source as array_source
from playwright.sync_api import sync_playwright
import ast, os, sys, contextlib, io, json, random
from pathlib import Path

specs = []


def case(group, q, body, extra=None):
    specs.append((group, q, body, extra))


def loop(q, *spec):
    case(
        "withheld loop" if spec in HOLD else "loop", q, fill(loop_code(*spec), q), spec
    )


loop("create a while loop", "while", "print", "all", "up", 0)
loop(
    "Give me a while loop to print the numbers from 11 to 27",
    "while",
    "print",
    "all",
    "up",
    2,
)
loop(
    "Use a for loop to print the numbers from 18 to 25", "for", "print", "all", "up", 2
)
loop(
    "Can you count down from 37 to 8 with a while loop?",
    "while",
    "print",
    "all",
    "down",
    2,
)
loop("Print odd integers from 11 to 62 with a for loop", "for", "print", "odd", "up", 2)
loop(
    "Sum even numbers from 8 to 104 using a while loop", "while", "sum", "even", "up", 2
)
loop(
    "Write a for loop to multiply integers from 3 to 9",
    "for",
    "product",
    "all",
    "up",
    2,
)
loop(
    "Use a while loop to print squares of odd numbers from 7 to 19",
    "while",
    "square",
    "odd",
    "up",
    2,
)
loop(
    "Sum even numbers from 30 down to 6 using a for loop",
    "for",
    "sum",
    "even",
    "down",
    2,
)
loop(
    "Build a list of even numbers up to 108 with a while loop",
    "while",
    "collect",
    "even",
    "up",
    1,
)
loop(
    "Create a for loop to print cubes of numbers from 5 to 14",
    "for",
    "cube",
    "all",
    "up",
    2,
)
loop(
    "Sum odd values from 75 down to 9 using a while loop",
    "while",
    "sum",
    "odd",
    "down",
    2,
)
loop(
    "Write a for loop to multiply odd integers from 3 to 13",
    "for",
    "product",
    "odd",
    "up",
    2,
)
queries = [
    "Keep even numbers then square them then sum them",
    "Drop duplicates then sort in descending order",
    "Lowercase then remove punctuation then count words",
    "Keep positive numbers then double each value then compute the average",
    "Strip whitespace then convert to uppercase then split into words",
    "Select odd numbers then double them then return the count",
]
for q, s in zip(queries, HELD):
    case("withheld chain", q, chain_source(s), s)
simple = {key: code for names, code in entries() for key in names}
for name in [
    "if else",
    "class",
    "stack",
    "queue",
    "linked list",
    "binary search tree",
    "breadth first search",
    "depth first search",
    "decorator",
    "try except",
    "read csv",
    "parse json",
    "word frequency",
    "calculator",
    "merge intervals",
    "factorial with a while loop",
    "fizzbuzz",
    "nested for loops",
    "generator",
    "async function",
]:
    assert name in simple, name
for q, name in [
    ("Show me an if else block", "if else"),
    ("How do I define a class in Python?", "class"),
    ("Can you make a stack class with push and pop?", "stack"),
    ("Code a FIFO queue using Python", "queue"),
    ("A linked list implementation please", "linked list"),
    ("Write a binary search tree with insert and contains", "binary search tree"),
    ("Traverse a graph using BFS", "breadth first search"),
    ("Write DFS in Python", "depth first search"),
    ("I want to see a Python decorator", "decorator"),
    ("Please show try and except in Python", "try except"),
    ("Read a CSV file into a list of dictionaries", "read csv"),
    ("Parse a JSON string and return a dictionary", "parse json"),
    ("Count how often each word appears in a sentence", "word frequency"),
    ("Make a basic calculator in Python", "calculator"),
    ("Merge overlapping intervals in a list", "merge intervals"),
    ("Write an iterative factorial using while", "factorial with a while loop"),
    ("Implement fizz buzz for me", "fizzbuzz"),
    ("Give me a pair of nested for loops", "nested for loops"),
    ("Please demonstrate a generator function", "generator"),
    ("Use async await in a simple function", "async function"),
]:
    case("everyday", q, simple[name])
oss = json.loads((R / "programs.json").read_text())
for q, k in [
    ("Implement merge sort for a list of integers", "merge-sort"),
    ("Can you do binary search over sorted numbers?", "binary-search"),
    ("Reverse a string for me", "reverse"),
    ("Check if a given number is prime", "prime-check"),
    ("Print the Fibonacci sequence as a list", "fibonacci"),
]:
    case("everyday", q, next(r["code"] for r in oss if r["key"] == k))
pr = {
    block.split("\n")[0].split("|")[0]: block.split("\n", 1)[1] + "\n"
    for block in (R / "practical.txt").read_text().strip().split("\n---\n")
}
for q, k in [
    ("Please create a simple REST API", "build a rest api"),
    ("Write a hello world app using Flask", "flask"),
    ("I want a sample SQL select using SQLite", "select sql"),
    ("Set up a SQLite table for me", "sqlite"),
    ("Make an HTTP GET request and parse JSON", "call an api"),
    ("Use pandas to read a CSV", "read a csv with pandas"),
    ("How can I parse command line arguments?", "parse command line arguments"),
    (
        "Display hello world 16 times with a while loop",
        "while loop to print hello world 5 times",
    ),
]:
    case("applications", q, fill(pr[k], q))
alg = json.loads((R / "algorithms.json").read_text())
for q, k in [
    ("Find edit distance between two strings", "edit_distance"),
    ("How do I get the longest word in text?", "longest_word"),
    ("Compute the area of a triangle", "area_triangle"),
    ("Check for an Armstrong number", "armstrong_number"),
    ("Convert Celsius to Kelvin", "celsius_to_kelvin"),
    ("Check whether a string is a pangram", "is_pangram"),
]:
    case("algorithms", q, alg[k]["code"])
case("arrays", "create a search for a 2d array", array_source(2, "first", "eq"))
case(
    "arrays", "Count negative numbers inside a 3D list", array_source(3, "count", "neg")
)
assert len(specs) == 60


def execute(out, group, s, q):
    if "loop" in group:
        import re

        nums = [int(x) for x in re.findall(r"\d+", q)]
        a, b = (1, 5) if not nums else (1, nums[0]) if len(nums) == 1 else nums
        assert 0 <= a <= 200 and 0 <= b <= 200
        k = 1 if b >= a else -1
        values = [
            x
            for x in range(a, b + k, k)
            if s[2] == "all" or (x % 2 == 1) == (s[2] == "odd")
        ]
        import math

        expected = {
            "print": values,
            "sum": [sum(values)],
            "collect": [values],
            "product": [math.prod(values)],
            "square": [x * x for x in values],
            "cube": [x**3 for x in values],
        }[s[1]]
        buff = io.StringIO()
        with contextlib.redirect_stdout(buff):
            exec(compile(out, "checked loop", "exec"), {})
        assert [ast.literal_eval(v) for v in buff.getvalue().splitlines()] == expected
        return 1
    if group == "withheld chain":
        env = {}
        exec(compile(out, "checked transformation", "exec"), env)
        f = env["transform"]
        rng = random.Random(215)
        for n in range(32):
            xs = [rng.randint(-8, 8) for _ in range(n)]
            text = "  Hello,   WoRLD!  " * n
            if s[0] == "evens":
                arg, expected = xs, sum(v**2 for v in xs if v % 2 == 0)
            elif s[0] == "dedup":
                arg, expected = xs, sorted(set(xs), reverse=True)
            elif s[0] == "lower":
                arg, expected = text, 2 * n
            elif s[0] == "pos":
                vals = [x * 2 for x in xs if x > 0]
                arg, expected = xs, sum(vals) / len(vals) if vals else None
            elif s[0] == "trim":
                arg, expected = text, ["HELLO,", "WORLD!"] * n
            else:
                arg, expected = xs, sum(v % 2 for v in xs)
            assert f(arg) == expected
        return 32
    # Additional reviewed references. Never run an arbitrary browser completion.
    checks = {
        "search": [
            (([[4], [], [3, 3]], 3), (2, 0)),
            (([[1, 3], [3]], 3), (0, 1)),
            (([], 4), None),
            (([[3]], 4), None),
        ],
        "count": [(([[], [[-3, 7], [-1, 0]]],), 2), (([],), 0)],
        "safe_divide": [((10, 2), 5), ((3, 0), None)],
        "parse_json": [(('{"key":[5]}',), {"key": [5]})],
        "word_counts": [(("Cat! cat and dog",), {"cat": 2, "and": 1, "dog": 1})],
        "calculate": [((4, "+", 2), 6), ((4, "/", 2), 2), ((2, "*", -3), -6)],
        "merge_intervals": [
            (([[2, 4], [1, 3], [5, 7]],), [[1, 4], [5, 7]]),
            (([],), []),
        ],
        "factorial": [((0,), 1), ((5,), 120)],
        "merge_sort": [(([4, 1, 0, -2, 4],), [-2, 0, 1, 4, 4]), (([],), [])],
        "binary_search": [(([1, 7, 9], 9), 2), (([], 0), None), (([2, 3], 1), None)],
        "reverse": [(("abc",), "cba"), (("",), "")],
        "fibonacci": [((0,), []), ((1,), [0]), ((7,), [0, 1, 1, 2, 3, 5, 8])],
        "edit_distance": [(("cat", "cut"), 1), (("", "abc"), 3)],
        "longest_word": [(("red green",), "green"), (("",), "")],
        "armstrong_number": [((153,), True), ((154,), False)],
        "celsius_to_kelvin": [((0,), 273.15), ((-15,), 258.15)],
    }
    entry = next(
        (
            node.name
            for node in ast.parse(out).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        ),
        None,
    )
    if entry in checks or entry in (
        "Stack",
        "Queue",
        "read_csv",
        "items_named",
        "create_database",
    ):
        import tempfile, sqlite3

        env = {}
        exec(compile(out, "reviewed result", "exec"), env)
        f = env[entry]
        if entry in checks:
            for args, expected in checks[entry]:
                assert f(*args) == expected, (entry, args, expected)
            return len(checks[entry])
        if entry == "Stack":
            box = f()
            box.push(1)
            box.push(2)
            assert (box.peek(), box.pop(), box.pop()) == (2, 2, 1)
        if entry == "Queue":
            box = f()
            box.enqueue(3)
            box.enqueue(4)
            assert (box.dequeue(), box.dequeue()) == (3, 4)
        if entry == "read_csv":
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sample.csv"
                content = 'city,count\n"London, ON",3\n'
                path.write_text(content)
                assert f(path) == [{"city": "London, ON", "count": "3"}]
                assert path.read_text() == content
        if entry == "items_named":
            with contextlib.closing(sqlite3.connect(":memory:")) as db:
                db.execute("create table items (id integer, name text)")
                db.executemany("insert into items values (?,?)", [(1, "A"), (2, "B")])
                assert f(db, "B") == [(2, "B")]
        if entry == "create_database":
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sample.db"
                f(path)
                with contextlib.closing(sqlite3.connect(path)) as db:
                    assert db.execute("select id,name from items").fetchall() == []
        return 1
    return 0


def run():
    assert all(code not in {loop_code(*s) for s in HOLD} for _, code in loop_examples())
    assert all(code not in {chain_source(s) for s in HELD} for _, code in chain_pairs())
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        errs = []
        page.on("pageerror", lambda err: errs.append(str(err)))
        page.goto(Path(sys.argv[1]).resolve().as_uri())
        page.wait_for_function("!document.querySelector('#go').disabled")
        for i, (group, q, ref, s) in enumerate(specs):
            if i == 5:
                page.set_viewport_size({"width": 1280, "height": 850})
            page.fill("#prompt", q)
            page.click("#go")
            page.wait_for_function("!document.querySelector('#go').disabled")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            out = page.text_content("#code") if page.is_visible("#result") else ""
            if not i:
                assert out == ref
                if os.getenv("SHOTS"):
                    page.screenshot(path="/tmp/while21.png", full_page=True)
                with page.expect_download() as dl:
                    page.click("#save")
                assert dl.value.path().read_text() == out
            try:
                compile(out, "output", "exec")
                valid = bool(out)
            except SyntaxError:
                valid = False
            exact = out == ref
            checks = execute(out, group, s, q) if exact else 0
            if not exact:
                print("MISS", q, repr(out[:68]), flush=True)
            results.append(
                dict(
                    group=group,
                    request=q,
                    output=out,
                    compiled=valid,
                    exact=exact,
                    executions=checks,
                )
            )
        assert not errs, errs
        browser.close()
    aggregate = {}
    for group in ["total"] + list(dict.fromkeys(r["group"] for r in results)):
        g = [r for r in results if group == "total" or r["group"] == group]
        aggregate[group] = dict(
            prompts=len(g),
            executed_prompts=sum(x["executions"] > 0 for x in g),
            **{k: sum(r[k] for r in g) for k in ["exact", "compiled", "executions"]}
        )
    print(aggregate)
    (R / "report.json").write_text(
        json.dumps(dict(aggregate=aggregate, results=results), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
