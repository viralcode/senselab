"""Offline test of real generated programs, corrections and retained modes."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import os, sys


def test(path):
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = b.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.set_default_timeout(160000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(path.resolve().as_uri())

        def checkwidth():
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        def click(id):
            page.click("#" + id + "29")

        def run():
            click("test")
            page.locator("#test29:enabled").wait_for()
            return page.inner_text("#result29")

        def ask(name=""):
            if name:
                page.locator("#examples29").get_by_text(name, exact=True).click()
            click("write")
            page.locator("#answer29").wait_for()
            checkwidth()
            return page.input_value("#code29")

        checkwidth()
        if os.getenv("SCREEN"):
            page.screenshot(path="/tmp/studio29.png")
        print(ask(), flush=True)
        assert "Test passed" in run()
        for name in ["2D search", "Reverse text", "While loop"]:
            print(ask(name), flush=True)
            output = run()
            if name == "While loop":
                assert "0\n1\n2\n3\n4" in output, output
            else:
                assert "Test passed" in output, output
        old = ask("Custom score")
        correction = "def solve(data):\n    return sum(data) + 2\n"
        assert old != correction
        page.fill("#code29", correction)
        assert "Test passed" in run()
        page.locator("#lesson29 summary").click()
        click("learn")
        msg = page.inner_text("#learned29")
        assert "Learned" in msg, (msg, errors)
        print(msg, flush=True)
        page.reload()
        assert ask("Custom score") == correction
        page.fill("#args29", "[[4,1,8]]")
        page.fill("#want29", "15")
        assert "Test passed" in run()
        click("undo")
        assert ask("Custom score") == old
        ask("Reverse text")
        page.fill("#want29", "8")
        click("fix")
        page.locator("#fix29:enabled").wait_for()
        assert "Test passed" in page.inner_text("#result29"), page.inner_text(
            "#result29"
        )
        print(
            "Repair:",
            page.inner_text("#origin29"),
            page.input_value("#code29"),
            flush=True,
        )
        for tab in (
            []
            if "Studio" in path.name
            else ["classic28", "lists28", "raw28", "studio29"]
        ):
            page.click("[data-view=" + tab + "]")
            assert page.is_visible("#" + tab)
            checkwidth()
        assert not errors, errors
        print("Offline page passed")
        b.close()


if __name__ == "__main__":
    test(Path(sys.argv[1]))
