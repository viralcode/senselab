"""Run offline, including the optional user-selected GGUF when provided."""

import sys, os, time, json
from pathlib import Path
from playwright.sync_api import sync_playwright

R = Path(__file__).resolve().parent
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
    page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
    errors = []
    page.on("pageerror", lambda e: print("error", e) or errors.append(str(e)))
    page.goto(Path(sys.argv[1]).resolve().as_uri())
    page.wait_for_function("!document.getElementById('go').disabled")
    page.click("#go")
    page.wait_for_function("!document.getElementById('go').disabled")
    expected = json.loads((R / "results.json").read_text())["rows"][0]["source"]
    print(page.inner_text("#code"), flush=True)
    assert page.text_content("#code") == expected
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    if os.getenv("SHOTS"):
        page.screenshot(path="/tmp/sense20.png", full_page=True)
    with page.expect_download() as dl:
        page.click("#save")
    assert dl.value.path().read_text() == expected
    for i in range(5):
        page.locator("#examples button").nth(i).click()
        page.wait_for_function("!document.getElementById('go').disabled")
        assert page.is_visible("#result")
        print(i, page.locator("#code").inner_text().splitlines()[0])
    for row in json.loads((R / "results.json").read_text())["rows"]:
        page.fill("#prompt", row["q"])
        page.click("#go")
        page.wait_for_function("!document.getElementById('go').disabled")
        assert (
            page.is_visible("#result") and page.text_content("#code") == row["source"]
        ), row["q"]
    print("All 54 outputs verified against the exported model")
    page.fill("#prompt", "make a binary search tree")
    page.click("#go")
    page.wait_for_selector("#error")
    assert not page.is_visible("#result")
    page.set_viewport_size({"width": 1180, "height": 800})
    page.click("#general")
    assert page.is_disabled("#go")
    page.set_input_files("#weights", str(R / "test_prompts.json"))
    page.wait_for_selector("#error")
    print("basic checks passed")
    if len(sys.argv) > 2:
        page.set_input_files("#weights", str(Path(sys.argv[2]).resolve()))
        page.wait_for_function(
            "!document.getElementById('go').disabled", timeout=140000
        )
        print("loaded")
        page.fill(
            "#prompt",
            "Write a one-line Python function named triple(n) that returns n times 3. No example usage.",
        )
        page.click("#go")
        for i in range(100):
            page.wait_for_timeout(3000)
            print(
                i,
                page.text_content("#meta"),
                page.text_content("#code")[-80:],
                page.text_content("#error")[:80],
                flush=True,
            )
            if not page.is_disabled("#prompt"):
                break
        assert not page.is_disabled("#prompt") and "def triple" in page.inner_text(
            "#code"
        )
    assert not errors
    browser.close()
