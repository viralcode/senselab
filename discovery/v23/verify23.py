"""Offline UI and behavioral tests of the assembled browser model."""

import json
import os
import random
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from corpus import ROOT

# isort: split
import verify
from benchmark import execute, predict, preload


def check_ui(html):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(html.resolve().as_uri())
        page.locator("#go:enabled").click()
        page.locator("#go:enabled").wait_for()
        assert page.is_visible("#result"), page.inner_text("#error")
        assert page.inner_text("#out") == ""

        def run():
            page.click("#test")
            page.locator("#test:enabled").wait_for()
            return page.inner_text("#out")

        result = run()
        print(result)
        assert "3/3 tests passed" in result, result
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if os.getenv("SCREENSHOT"):
            page.screenshot(path=os.environ["SCREENSHOT"], full_page=True)
        original = page.inner_text("#code")
        page.click("#addCase")
        assert not page.inner_text("#out")
        assert "needs an expected result" in run()
        x, y = page.locator(".case").last.locator("input").all()
        x.fill("[")
        y.fill("0")
        assert "valid JSON" in run()
        x.fill("[[2,3,4]]")
        result = run()
        assert "No match" in result and "3/4" in result, result
        assert page.inner_text("#code") == original
        y.fill("72")
        assert "4/4" in run()
        page.click("#addCase")
        assert not page.is_visible("#addCase")
        page.locator(".case button").last.click()
        assert page.is_visible("#addCase")
        page.locator("#examples").get_by_text("Remove vowels", exact=True).click()
        page.locator("#go:enabled").wait_for()
        assert page.locator(".case").count() == 0
        assert "Example passed" in run()
        assert not errors, errors
        browser.close()


def combinations(html):
    # These predicate/operation pairs are excluded in corpus.reductions.
    # Compute targets independently from the training code generator.
    tasks = [
        (
            "sum of cubes of even numbers",
            lambda xs: sum(n**3 for n in xs if n % 2 == 0),
        ),
        ("sum of squares of odd numbers", lambda xs: sum(n * n for n in xs if n % 2)),
        ("cubes of positive numbers", lambda xs: [n**3 for n in xs if n > 0]),
        ("squares of negative numbers", lambda xs: [n * n for n in xs if n < 0]),
        (
            "average of values greater than a given number",
            lambda xs, k: sum(v) / len(v) if (v := [n for n in xs if n > k]) else None,
        ),
        (
            "sum of squares of numbers below a threshold",
            lambda xs, k: sum(n * n for n in xs if n < k),
        ),
        (
            "squares of multiples of an integer",
            lambda xs, k: [n * n for n in xs if n % k == 0],
        ),
        ("double the nonnegative numbers", lambda xs: [2 * n for n in xs if n >= 0]),
    ]
    prompts = ["Find the " + name + " in a list" for name, _ in tasks]
    rng = random.Random(2311)
    arrays = [[rng.randint(-14, 14) for _ in range(i * 2)] for i in range(12)]
    lib = preload()
    results = []
    for i, (prompt, (_, target), code) in enumerate(
        zip(prompts, tasks, predict(html, prompts), strict=True)
    ):
        checks = []
        for j, xs in enumerate(arrays):
            args = [xs, 2 + j % 5] if 4 <= i <= 6 else [xs]
            checks.append(
                f"assert solve({', '.join(map(repr, args))}) == {target(*args)!r}"
            )
        status = execute(lib, code, {"test_setup_code": "", "test_list": checks})
        print(prompt, status)
        results.append({"request": prompt, "output": code, "status": status})
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    path = Path(sys.argv[1])
    check_ui(path)
    verify.interaction(path)
    combos = combinations(path)
    sequences = verify.measure(path)["sequences"]

    def summarize(rows):
        misses = [x for x in rows if x["status"] != "pass"]
        return {
            "passed": len(rows) - len(misses),
            "total": len(rows),
            "inputs_per_program": 12,
            "failures": misses,
        }

    report = {
        "combinations": summarize(combos),
        "sequences": summarize(sequences),
        "predictions": combos,
    }
    (ROOT / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
