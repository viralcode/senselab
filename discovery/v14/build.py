"""Build the interactive replay from frozen inputs. No ranks, groups or scores are embedded."""

from benchmark import HERE, W, np, json, episodes
import base64, sys, html

A = np.hstack([np.load(W / ("blind." + k + ".npy")) for k in ["mini", "project"]])
texts = json.loads((W / "blind.json").read_text())
labels = json.loads((W / "score-only.json").read_text())
selected = [e for e in episodes(False) if e["seed"] == 12 and e["draw"] < 6]


def pack(i):
    return [
        " ".join(texts[i].split()),
        labels[i],
        base64.b64encode(A[i].astype("<f4").tobytes()).decode(),
    ]


sets = [
    dict(n=len(e["ids"]), items=[pack(i) for i in e["ids"] + e["q"]]) for e in selected
]
data = json.dumps(sets, separators=(",", ":")).replace("<", r"\u003c")
(W / "demo.json").write_text(data)
if __name__ == "__main__":
    page = (
        (HERE / "demo.html")
        .read_text()
        .replace("/*ENGINE*/", (HERE / "engine.js").read_text())
        .replace("/*CASES*/", data)
    )
    page = page.replace(
        "LICENSE_TEXT", html.escape((HERE.parent / "FewRel-LICENSE.txt").read_text())
    )
    from pathlib import Path

    Path(sys.argv[1]).write_text(page)
