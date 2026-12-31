"""End-to-end evidence tests for the offline file and optional desktop reader."""

from pathlib import Path
import os, sys, re
from playwright.sync_api import sync_playwright

desktop = len(sys.argv) > 1 and sys.argv[1].startswith("http://")
address = (
    sys.argv[1]
    if desktop
    else Path(sys.argv[1] if len(sys.argv) > 1 else "SenseLab16.1.html")
    .resolve()
    .as_uri()
)
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.set_default_timeout(75000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "response", lambda r: errors.append(str(r.status)) if r.status >= 400 else None
    )
    page.goto(address)

    def wait():
        page.wait_for_function("() => !document.querySelector('#submit').disabled")

    wait()

    def query(q):
        page.fill("#prompt", q)
        page.click("#submit")
        wait()
        assert not page.inner_text("#warning"), page.inner_text("#warning")

    def check(term, n):
        assert page.locator(".note .quote").count() == n, page.inner_text("#hits")[:550]
        sources = []
        for item in page.locator(".note .evidence").all():
            ref = item.locator("a")
            target = page.locator(ref.get_attribute("href"))
            text = item.locator(".quote").inner_text().strip("“”")
            assert text in target.locator("blockquote").inner_text()
            assert re.search(r"\b" + term + r"\b", text, re.I), text
            sources.append(ref.inner_text().split(" · ")[0])
        assert len(set(sources)) == n
        assert "a trumpet" not in page.inner_text(".note").lower()
        assert not re.search(
            r"\b(?:of|the|in|and|with|to)\s*”", page.inner_text(".note"), re.I
        )
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

    def test(q, term, n=2):
        query(q)
        check(term, n)
        if desktop:
            page.get_by_text("Ask the local reader", exact=True).click()
            page.wait_for_function("() => !document.querySelector('.note button')")
            assert "Ranked by the local reader" in page.inner_text(
                ".note"
            ), page.inner_text(".note")
            check(term, n)
        print(
            q,
            page.inner_text(".note")
            .split("Selected wording")[0]
            .strip()
            .replace("\n", " "),
            flush=True,
        )

    test("Compare peace in the Bible and the Quran", "peace")
    test("Compare peace across both religions", "peace")
    test("Compare mercy in the Bible and Qur’an", "mercy")
    test("What does the Bhagavad Gita say about duty?", "duty", 1)
    test("How can I overcome anger in the Dhammapada?", "anger", 1)
    test("Compare wisdom in the Analects and Tao Te Ching", "wisdom")
    test("Compare justice in the Quran and Bible", "justice")
    test("Compare love in the Bible and Gita", "love")
    test("Compare peace in the Gita, Quran and Bible", "peace", 3)
    query("Compare forgiveness in the Dhammapada and Bible")
    assert "Insufficient evidence" in page.inner_text(".note")
    assert not page.locator(".note .quote").count()
    query("Compare xxyzzyzz in the Bible and Quran")
    assert not page.locator(".note").count()
    page.click("#try summary")
    for op in ["Use image", "Use audio"]:
        page.get_by_text(op, exact=True).nth(4).click()
        page.wait_for_function(
            "() => !document.querySelector('#signals').textContent.includes('Computing')"
        )
        assert "peace" in page.inner_text("#signals")
        test("Compare the Bible and the Quran", "peace")
        if op == "Use image":
            page.get_by_text("Remove", exact=True).click()
    page.get_by_text("Use image", exact=True).nth(4).click()
    page.wait_for_function(
        "() => !document.querySelector('#signals').textContent.includes('Computing')"
    )
    test("Compare the Bible and the Quran", "peace")
    page.get_by_text("Use audio", exact=True).first.click()
    page.wait_for_function(
        "() => document.querySelector('#warning').textContent.includes('disagree')"
    )
    page.click("#submit")
    assert not page.locator("#hits .note").count()
    assert not errors, errors
    print(
        "Passed 12 answer cases, missing source, unknown topic and conflicting inputs."
    )
    browser.close()
