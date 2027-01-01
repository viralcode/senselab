"""Check local browser inference, the displayed steps, Python and an abstention."""

import os
import sys
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def verify(html):
    report = json.loads(Path(__file__).with_name("results.json").read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.set_default_timeout(110000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(html.resolve().as_uri())
        ready = page.locator("#go:enabled")
        ready.wait_for()
        for label, idx, button in [
            ("new_english", 0, None),
            ("reworded", 0, "25M · Reworded"),
            ("new_english", 22, None),
            ("original", 7, None),
        ]:
            case = report[label]["rows"][idx]
            if button:
                page.get_by_role("button", name=button).click()
            else:
                if idx:
                    page.fill("#prompt", case["prompt"])
                page.click("#go")
            ready.wait_for()
            assert page.is_visible("#result"), (errors, page.inner_text("#error"))
            assert "25M" in page.inner_text("#author")
            assert page.text_content("#code") == case["code"], (
                page.text_content("#code"),
                case,
            )
            assert page.locator("#steps li").all_text_contents() == [
                text.replace("@1@", val or "") for text, val in case["instructions"]
            ]
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            if idx == 0:
                page.click("#test")
                page.locator("#test:enabled").wait_for()
                out = page.inner_text("#out")
                print(out, flush=True)
                assert "Example passed" in out
            print(label, idx, "matched", flush=True)
        page.select_option("#engine", "auto")
        page.fill(
            "#prompt",
            "copy the numbers then do not sort ascending then return the list",
        )
        page.click("#go")
        ready.wait_for()
        assert page.is_visible("#error") and not page.is_visible("#result")
        assert not errors, errors
        browser.close()
        print("Offline checks passed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
