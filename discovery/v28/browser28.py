"""Offline tests of actual Python, updates, storage, mobile layout and token parity."""

import os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def qa(path, writer):
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = b.new_page(viewport=dict(width=390, height=844), offline=True)
        page.set_default_timeout(45000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(path.resolve().as_uri())

        def click(id):
            page.click("#" + id)

        def select(id):
            page.click(f'button[data-view="{id}"]')
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

        def text(id):
            return page.inner_text("#" + id)

        def saved():
            return page.evaluate("JSON.parse(localStorage.getItem('sense28:list:v1'))")

        select("lists28")
        click("solve28")
        assert "1 counterexample" in text("out28"), (text("out28"), errors)
        code = text("src28")
        click("check28")
        page.locator("#check28:enabled").wait_for()
        assert "passed 4" in text("verified28"), (text("verified28"), errors)
        click("learn28")
        first = saved()
        assert (
            first
            and first["after"] < first["before"]
            and any(any(v for v in r) for r in first["delta"])
        )
        page.reload()
        select("lists28")
        assert "1 / 12" in text("stored28")
        click("solve28")
        assert text("src28") == code
        page.fill("#pairs28", "[[[1,2,3],[3,2,1]],[[6,4],[4,6]]]")
        click("solve28")
        click("check28")
        page.locator("#check28:enabled").wait_for()
        assert "passed 2" in text("verified28")
        click("learn28")
        assert "2 / 12" in text("stored28"), text("verified28")
        click("undo28")
        assert saved() == first
        click("reset28")
        assert saved() is None
        page.fill("#pairs28", "[[[1,2,3],[2,4,6]],[[4,1],[8,2]]]")
        click("solve28")
        assert page.is_visible("#probe28")
        page.fill("#answer28", "[4,6,4,0,10]")
        click("refine28")
        assert "abs(" in text("src28")
        page.fill("#pairs28", "[[[1],[1]],[[1],[2]]]")
        click("solve28")
        assert "different" in text("out28") and not page.is_visible("#found28")
        print(
            "Learning, replay, persistence, undo, reset, invalid inputs passed",
            flush=True,
        )
        select("raw28")
        if writer:
            from direct import generate, open_writer, torch

            torch.set_num_threads(1)
            model, codec = open_writer(writer)
            for index, (q, prefix) in enumerate(
                [
                    (page.input_value("#query28"), ""),
                    ("create a while loop", ""),
                    ("create a search for a 2d array", ""),
                    (
                        "keep even numbers then cube each then return the sum",
                        "def solve(data):",
                    ),
                ]
            ):
                page.fill("#query28", q)
                page.fill("#prefix28", prefix)
                click("write28")
                page.locator("#write28:enabled").wait_for()
                source = page.text_content("#code28")
                ref, ok = generate(model, codec, q, prefix)
                assert source == ref, (q, source, ref, text("status28"), errors)
                assert source and ok
                print(q, repr(source), flush=True)
                args, expected = [
                    ([[-2, 0, 3, 4]], 25),
                    ([3], "0\n1\n2"),
                    ([[[1, 2], [3, 4]], 3], [1, 0]),
                    ([[-2, 3, 4]], 56),
                ][index]
                run = page.evaluate(
                    "([code,args])=>window.runLocal(code,args)", [source, args]
                )
                if index == 1:
                    assert run.get("log", "").strip() == expected, run
                else:
                    assert run.get("value") == expected, run
            page.select_option("#model28", "mixed28")
            page.fill(
                "#query28", "keep positive numbers then square each then return the sum"
            )
            page.fill("#prefix28", "")
            click("write28")
            page.locator("#write28:enabled").wait_for()
            ref, ok = generate(
                *open_writer(writer.with_name("mixed")), page.input_value("#query28")
            )
            assert page.text_content("#code28") == ref and ok
            click("run28")
            page.locator("#run28:enabled").wait_for()
            assert "Returned 25" in text("runout28"), text("runout28")
        assert not errors, errors
        b.close()


if __name__ == "__main__":
    qa(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
