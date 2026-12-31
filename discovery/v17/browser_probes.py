"""Run the actual file with collection filters and no supplied passage IDs."""

import json, os, sys, re, string
from pathlib import Path
from playwright.sync_api import sync_playwright
from corpus import rows, ROOT
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("page", type=Path)
parser.add_argument("--out", type=Path, default=ROOT / "browser_probes.json")
parser.add_argument("--cases", type=Path, default=ROOT / "probes.json")
args = parser.parse_args()


def normalize(s):
    plain = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", plain).split()


corpus = rows()
cases = json.loads(args.cases.read_text())
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    page = browser.new_page(viewport=dict(width=390, height=844))
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(args.page.resolve().as_uri())
    wait = lambda: page.wait_for_function(
        "() => !document.querySelector('#submit').disabled"
    )
    wait()
    assert page.locator("#source option").count() == 67
    records = []
    for i, q, a in cases:
        # Unanswerable labels apply only to the supplied window. Other windows
        # can hold the requested information, so exclude these from whole-work QA.
        assert a in " ".join(corpus[i][4:]), (i, a)
        if not a:
            continue
        page.evaluate("document.getElementById('clear').click()")
        page.select_option("#source", corpus[i][0])
        page.fill("#prompt", q)
        page.click("#submit")
        wait()
        assert not page.inner_text("#warning")
        answer = page.locator(".factual strong")
        assert "Reader unavailable" not in page.inner_text("#hits")
        guess = answer.inner_text() if answer.count() else ""
        if guess:
            link = page.locator(".factual a").get_attribute("href")
            assert guess in page.locator(link + " blockquote").inner_text()
        found = any(
            normalize(a)
            and " " + " ".join(normalize(a)) + " " in " " + " ".join(normalize(s)) + " "
            for s in page.locator("article blockquote").all_inner_texts()
        )
        row = dict(
            q=q,
            work=corpus[i][0],
            gold=a,
            returned=guess,
            exact=normalize(a) == normalize(guess),
            gold_string_present=found,
        )
        records.append(row)
        print(q, "=>", guess, flush=True)
    assert not errors, errors
    browser.close()
    summary = dict(
        n=len(records),
        exact=sum(x["exact"] for x in records),
        answered=sum(bool(x["returned"]) for x in records),
        gold_string_present=sum(x["gold_string_present"] for x in records),
    )
    print(summary)
    args.out.write_text(
        json.dumps(dict(summary=summary, predictions=records), indent=2) + "\n"
    )
