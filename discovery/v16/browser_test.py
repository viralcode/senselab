from playwright.sync_api import sync_playwright
from pathlib import Path
import sys, os

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    page = b.new_page(viewport={"width": 390, "height": 844})
    page.set_default_timeout(40000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(
        sys.argv[1] if len(sys.argv) > 1 else Path("SenseLab16.1.html").resolve().as_uri()
    )
    page.wait_for_function("() => !document.querySelector('#submit').disabled")
    print(page.inner_text("#state"))
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

    def ask(prompt):
        page.fill("#prompt", prompt)
        page.click("#submit")
        page.wait_for_function("() => !document.querySelector('#submit').disabled")
        print(prompt, page.inner_text("#status"), page.inner_text("#warning"))
        print(page.locator("article h3").all_text_contents())

    ask("Compare mercy in the Bible and Quran")
    assert page.locator("article").count() == 2
    print(page.locator("article").first.inner_text()[:480])
    if len(sys.argv) > 1:
        page.get_by_text("Generate short extract").first.click()
        print("EXTRACT", page.locator("article p").first.inner_text(timeout=60000))
        page.wait_for_function(
            "() => !document.body.innerText.includes('Generating locally')",
            timeout=60000,
        )
        print(page.locator("article p").first.inner_text())
        page.get_by_text("Ask the local reader").click()
        page.wait_for_function(
            "() => !document.body.innerText.includes('Reading the matched')",
            timeout=60000,
        )
        print("ANSWER", page.inner_text(".note"))
    ask("What about the Gita?")
    ask("What does the Bhagavad Gita say about duty?")
    assert "Gita" in page.locator("article h3").first.inner_text()
    ask("John 3:16")
    assert "JOH 3:" in page.locator("article a").first.inner_text()
    ask("Who built the ark in the Bible?")
    assert "Which ark" in page.inner_text("#hits")
    page.get_by_text("Flood story", exact=True).click()
    page.wait_for_selector("article")
    print("FLOOD", page.locator("article a").all_text_contents())
    print(page.locator("article blockquote").first.inner_text()[:400])
    if len(sys.argv) > 1:
        page.get_by_text("Ask the local reader").click()
        page.wait_for_function(
            "() => !document.body.innerText.includes('Reading the matched')",
            timeout=60000,
        )
        print("ANSWER", page.inner_text(".note"))
    ask("zzzxxyzabc")
    assert page.locator("article").count() == 0
    page.click("#try summary")
    for i, w in enumerate(["mercy", "wisdom", "love", "anger", "peace"]):
        for control in ["Use image", "Use audio"]:
            page.get_by_text(control, exact=True).nth(i).click()
            page.wait_for_function(
                "() => !document.querySelector('#signals').textContent.includes('Computing')"
            )
            print(w, page.inner_text("#signals").replace("\n", " / "))
            assert w in page.inner_text("#signals")
        assert not page.inner_text("#warning")
    page.get_by_text("Use image", exact=True).first.click()
    page.wait_for_function(
        "() => document.querySelector('#warning').textContent.includes('disagree')"
    )
    page.get_by_text("Remove", exact=True).first.click()
    ask("")
    assert "peace" in page.locator("article blockquote").first.inner_text().lower()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.set_viewport_size({"width": 1120, "height": 920})
    page.click('[data-q^="Compare mercy"]')
    page.wait_for_selector("article")
    page.evaluate("window.scrollTo(0,0)")

    print("errors", errors)
    assert not errors
    b.close()
