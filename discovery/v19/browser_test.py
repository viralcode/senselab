"""Browser tests of the exported single file. No model server."""

import os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

path = Path(sys.argv[1]).resolve()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    page = b.new_page(viewport={"width": 390, "height": 844})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(path.as_uri())
    page.wait_for_function("document.querySelector('#go').disabled===false")

    def run():
        page.click("#go")
        page.wait_for_function("document.querySelector('#go').disabled===false")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        return page.inner_text("#result")

    if os.getenv("SHOTS"):
        page.screenshot(path="/tmp/disc.png")
    assert "def solve" in run()
    if os.getenv("SHOTS"):
        page.screenshot(path="/tmp/solve.png", full_page=True)
    assert "What should" in page.inner_text("#result")
    with page.expect_download() as dl:
        page.get_by_text("Save .py", exact=True).click()
    assert dl.value.path().read_text().count("assert solve(") == 8
    page.locator(".compare .chain button").first.click()
    page.wait_for_function("document.querySelector('#go').disabled===false")
    assert len(
        page.input_value("#q").splitlines()
    ) == 9 and "def solve" in page.inner_text("#result")
    page.fill(".probe", "[5,-1,5]")
    page.get_by_text("Run rule", exact=True).click()
    assert page.inner_text(".answer") == "9"
    page.select_option("#guide", "short")
    page.wait_for_function("document.querySelector('#go').disabled===false")
    assert "def solve" in page.inner_text("#result")
    page.fill("#q", "[0] = 1\n[0] = 3")
    assert "Conflicting" in run()
    page.fill("#q", "[0] = 0\n[1,2] = 3\n[2,2] = 4")
    assert "def solve" in run()
    page.fill("#q", "[] = 9\n[1,2] = 3")
    assert "No loop" in run()
    page.click("#math")
    print("Loop discovery, conflict, feedback and file checks passed")

    def submit(q):
        page.fill("#q", q)
        page.locator("#q").press("Enter")
        page.wait_for_function("document.querySelector('#go').disabled===false")
        s = page.inner_text("#result")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        print(q, s[:68].replace("\n", " "))
        return s

    for q, expected in [
        ("A box has 30 chocolates and 7 have been eaten. How many remain?", "23"),
        ("38459*7373", str(38459 * 7373)),
        ("3(x + 4) = 39", "x = 9"),
        ("2/3 + 1/6", "5/6"),
        ("What is 15% of 260?", "39"),
        ("A box contains 8 pens. How many pens in 13 boxes?", "104"),
    ]:
        submit(q)
        assert page.inner_text(".answer") == expected
        if q.startswith("3(") and os.getenv("SHOTS"):
            page.screenshot(path="/tmp/math19.png")
    assert "undefined" in submit("5/0")
    page.click("#code")
    assert "binary_search" in submit("Write a Python function for binary search")
    assert "def transform" in submit("Keep even numbers then square them then sum them")
    assert "Each function matches" in page.inner_text("#result")
    if os.getenv("SHOTS"):
        page.screenshot(path="/tmp/code19.png", full_page=True)
    with page.expect_download() as dl:
        page.get_by_text("Save .py", exact=True).click()
    s = dl.value.path().read_text()
    assert "def transform" in s and "CC BY" not in s
    assert "Unrecognized" in submit("implement a linked list")
    page.set_viewport_size({"width": 1240, "height": 860})
    page.select_option("#pick", "merge-sort")
    page.wait_for_function("document.querySelector('#go').disabled===false")
    assert "def merge_sort" in page.inner_text("#result")
    if os.getenv("SHOTS"):
        page.screenshot(path="/tmp/desktop19.png")
    assert (
        "calculator" in submit("create a calculator") or page.locator(".error").count()
    )
    assert not errors, errors
    print("No browser errors")
    b.close()
