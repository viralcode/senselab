"""Offline smoke test and direct parity check against the Python writer."""

import argparse
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(path, limit, start):
    results = json.loads(Path(__file__).with_name("results.json").read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.set_default_timeout(100000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(path.resolve().as_uri())
        page.locator("#go:enabled").wait_for()

        def check_result():
            page.locator("#go:enabled").wait_for()
            if not page.is_visible("#result"):
                raise AssertionError([page.inner_text("#error"), errors])
            assert "25M" in page.inner_text("#author")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            return page.text_content("#code")

        for title in (
            ()
            if start
            else ("25M · Sales totals", "25M · Clean words", "25M · Row sums")
        ):
            if title == "25M · Sales totals":
                page.click("#go")
            else:
                page.get_by_role("button", name=title).click()
            code = check_result()
            page.click("#test")
            page.locator("#test:enabled").wait_for()
            out = page.inner_text("#out")
            print(title, out, flush=True)
            assert "Example passed" in out, (code, out)
        page.select_option("#engine", "auto")
        for case in results["original"]["rows"][start:limit]:
            page.fill("#prompt", case["prompt"])
            page.click("#go")
            code = check_result()
            assert code == case["code"], (code, case)
            print(case["uid"], "matched", flush=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("html", type=Path)
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--start", type=int, default=0)
    a = p.parse_args()
    check(a.html, a.limit, a.start)
