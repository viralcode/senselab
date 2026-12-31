"""Development checks plus independently computed test data for new programs."""

import json
import os
import random
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from benchmark import execute, predict, preload

R = Path(__file__).resolve().parent


def interaction(html):
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = b.new_page(offline=True, viewport={"width": 390, "height": 844})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(Path(html).resolve().as_uri())
        page.set_default_timeout(12000)
        page.locator("#go:enabled").wait_for()

        def run():
            page.click("#test")
            page.locator("#test:enabled").wait_for()
            return page.inner_text("#out")

        def choose(s):
            page.locator("#examples").get_by_text(s, exact=True).click()
            page.locator("#go:enabled").wait_for()
            assert page.is_visible("#result"), page.inner_text("#error")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

        for title in [
            "Five steps",
            "While loop",
            "2D search",
            "Filter & sum",
            "Clean text",
            "Chain steps",
        ]:
            choose(title)
            out = run()
            assert "Example passed" in out or out == "1\n2\n3\n4\n5", out
            print(title, out[:52])
        page.fill("#expected", "999999")
        assert "No match" in run()
        page.click("#nums")
        for name, args, target in [
            ("Two inputs", [6, 8], 62),
            ("One input", [-9], 82),
            ("Three inputs", [2, 8, 7], 23),
        ]:
            choose(name)
            page.fill("#args", json.dumps(args))
            page.fill("#expected", str(target))
            out = run()
            print(name, page.inner_text("#code"), out)
            assert "Example passed" in out
        page.fill("#prompt", "2 -> 4\n2 -> 5\n3 -> 9")
        page.click("#go")
        page.locator("#go:enabled").wait_for()
        assert page.is_visible("#error") and not page.is_visible("#result")
        page.click("#words")
        page.set_viewport_size({"width": 1240, "height": 850})
        choose("While loop")
        with page.expect_download() as dl:
            page.click("#save")
        assert dl.value.path().read_text() == page.text_content("#code")
        assert not errors, errors
        b.close()


def sequences():
    rng = random.Random(2718)
    for i in range(40):
        a, b, c = rng.randint(51, 160), rng.randint(3, 22), rng.randint(2, 11)
        operations = [
            (
                f"keep values below {a}",
                lambda xs, limit=a: [n for n in xs if n < limit],
            ),
            (f"add {b} to each", lambda xs, delta=b: [n + delta for n in xs]),
            (f"multiply by {c}", lambda xs, factor=c: [n * factor for n in xs]),
            ("reverse them", lambda xs: xs[::-1]),
            ("sort descending", lambda xs: sorted(xs, reverse=True)),
            ("square the numbers", lambda xs: [n * n for n in xs]),
            ("keep odd numbers", lambda xs: [n for n in xs if n % 2]),
            ("remove duplicates", lambda xs: list(dict.fromkeys(xs))),
            (f"take first {c}", lambda xs, length=c: xs[:length]),
            ("take absolute values", lambda xs: list(map(abs, xs))),
        ]
        selection = rng.sample(operations, 4 + i % 4)
        if i % 2:
            selection.append(("sum them", sum))
        prompt = " then ".join(x[0] for x in selection)
        tests = []
        for j in range(12):
            x = [rng.randint(-100, 180) for _ in range(j * 2)]
            result = x
            for _, fn in selection:
                result = fn(result)
            tests.append(f"assert solve({x!r}) == {result!r}")
        yield prompt, {"test_setup_code": "", "test_list": tests}


def measure(html):
    lib = preload()
    prev = json.loads((R.parent / "v21/report.json").read_text())["results"]
    seq = list(sequences())
    prompts = [r["request"] for r in prev] + [q for q, _ in seq]
    outputs = predict(html, prompts)
    records = []
    for (q, task), code in zip(seq, outputs[len(prev) :]):
        records.append(
            {"request": q, "output": code, "status": execute(lib, code, task)}
        )
    old = [{"request": r["request"], "output": o} for r, o in zip(prev, outputs)]
    print(html, sum(x["status"] == "pass" for x in records), "of", len(records))
    return {"sequences": records, "development": old}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Browser verification requires assertions")
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python verify.py [baseline.html] SenseLab22.html")
    interaction(sys.argv[-1])
    if len(sys.argv) > 2:
        report = {Path(html).name: measure(html) for html in sys.argv[1:]}
        (R / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
