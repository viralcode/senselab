"""Offline browser, learned tests, storage, regression and safety checks."""

import json
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def run(html):
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = b.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.set_default_timeout(30000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(html.resolve().as_uri())

        def write(q):
            page.locator("#go:enabled").wait_for()
            page.fill("#prompt", q)
            page.click("#go")
            page.locator("#go:enabled").wait_for()
            if not page.is_visible("#result"):
                return ""
            return page.inner_text("#code")

        def run_case(args=None, target=None):
            if args is not None:
                page.fill("#args", json.dumps(args))
                page.fill("#expected", json.dumps(target))
            page.click("#test")
            page.locator("#test:enabled").wait_for()
            return page.inner_text("#out")

        default = page.input_value("#prompt")
        assert "x > -5" in write(default)
        assert page.inner_text("#author") == "Connected Transformer"
        assert page.inner_text("#out") == ""
        assert "3/3" in run_case()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#remember")
        assert "1 saved" in page.inner_text("#memorySize")
        page.reload()
        assert write(default)
        assert "Restored" in page.inner_text("#memoryNote")
        assert page.inner_text("#out") == ""
        page.click("#clearMemory")
        assert "0 saved" in page.inner_text("#memorySize")
        page.fill("#expected", "12345")
        assert "No match" in run_case()
        assert page.locator("#remember").is_disabled()
        for q, args, target in [
            ("Keep values > 5 then sum them", [[4, 5, 7]], 7),
            ("Keep values < 5 then sum them", [[4, 5, 7]], 4),
            (
                "Keep numbers above -5 then multiply by 2",
                [[-6, -5, -2, 0, 1]],
                [-4, 0, 2],
            ),
            ("Keep values >= -2.5 then sum them", [[-3, -2, 1]], -1),
            ("Write a function that returns a + b", [8, 2], 10),
            ("Write a function that returns a - b", [8, 2], 6),
            ("Return true if x >= y", [4, 5], False),
            ("Return a <= b", [2, 2], True),
            ("Create a search for a 2d array", [[[1, 2], [4, 9]], 9], [1, 1]),
            ("Remove vowels from a string", ["SenseLab"], "SnsLb"),
            ("Find the sum of cubes of even numbers in a list", [[-2, 0, 2, 4]], 64),
        ]:
            assert write(q), (q, page.inner_text("#error"))
            out = run_case(args, target)
            print(q, out.splitlines()[0], flush=True)
            assert "Example passed" in out or "3/3 tests passed" in out, (q, out)
        for start, stop in [(-3, 8), (3, -2)]:
            assert write(f"Print numbers from {start} to {stop} using a while loop")
            step = 1 if stop > start else -1
            assert run_case() == "\n".join(map(str, range(start, stop + step, step)))
        assert write("create a while loop")
        assert run_case() == "1\n2\n3\n4\n5"
        page.select_option("#engine", "connected")
        page.select_option("#arity", "1")
        assert not write("Return a + b")
        page.select_option("#arity", "2")
        assert write("Return a + b")
        page.set_viewport_size({"width": 1300, "height": 900})
        with page.expect_download() as saved:
            page.click("#save")
        assert saved.value.path().read_text() == page.text_content("#code")
        page.click("#nums")
        assert not page.is_visible("#settings")
        page.click("#go")
        page.locator("#go:enabled").wait_for()
        assert "Example passed" in run_case([6, 8], 62)
        assert not errors, errors
        print("Browser checks passed")
        b.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    run(Path(sys.argv[1]))
