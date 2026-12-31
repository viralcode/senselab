"""Render the matched scores, diagnostic and unedited examples."""

import json
from pathlib import Path

results = json.load(open("metrics.json"))
stories = json.load(open("samples.json"))
probes = json.load(open("recall.json"))
names = {
    "off": "Transformer only",
    "semantic": "Shared topic features alone",
    "isolated": "Isolated story networks",
    "linked": "Connected story networks",
    "cut_edges": "Connected with mixing disabled at test",
    "frequency": "Training frequency",
}


def row(*xs):
    return "| " + " | ".join(str(x) for x in xs) + " |"


def table(head, data):
    return "\n".join([row(*head), row(*(["---"] * len(head))), *data])


text = [
    "# Story writer results",
    "The connected model reduced perplexity by 0.148% relative to the Transformer alone. It made 62 fewer correct top choices. The separately trained isolated networks had slightly lower perplexity than the connected version. This run gives no evidence that peer exchange improved storytelling.",
    "## Next-token prediction",
    f"""All five conditions use the same quantized Transformer. The plan uses the first 48 tokens, including the start marker. We score up to 64 subsequent tokens per story using the true preceding tokens. The 1,744 evaluation stories supplied {results["test"]["linked"]["targets"]:,} non-padding targets. We selected a scale of {results["strength"]} for the connected model using 256 separate development stories and reused that value for all plan variants. Lower perplexity is better.""",
    table(
        ["Condition", "Perplexity", "Top choice correct", "Accuracy"],
        [
            row(
                names[k],
                f"{v['perplexity']:.5f}",
                f"{v['correct']:,}",
                f"{100 * v['accuracy']:.3f}%",
            )
            for k, v in results["test"].items()
        ],
    ),
    "Each comparison below uses the connected model as the numerator. Negative values favor it. Approximate 95% intervals resample whole evaluation stories in 2,000 paired draws. They exclude training variation.",
    table(
        ["Compared with", "Change in perplexity", "Interval"],
        [
            row(names[k], f"{v[0]:+.4f}%", f"{v[1]:+.4f}% to {v[2]:+.4f}%")
            for k, v in results["relative_ppl_percent"].items()
        ],
    ),
    "## Topic prediction",
    "Each planner predicts topics for the next 128 tokens. A hit requires one of the six highest predictions to overlap with up to eight target topic tokens. A word already seen in the opening can count. Mean negative log likelihood (NLL) scores the whole distribution. The semantic and cut-edge rows ablate the connected model after training. The isolated row uses a separately trained model.",
    table(
        ["Condition", "Mean NLL", "At least one hit", "Rate"],
        [
            row(
                names[k],
                f"{v['nll']:.5f}",
                v["top6_hits"],
                f"{v['top6_hits'] / v['stories']:.2%}",
            )
            for k, v in results["topic"].items()
        ],
    ),
    "## Remembering a detail",
    "This exploratory two-choice test compares the logit of the correct color with the other color. Two characters own differently colored balls. We reverse the assignment and vary the character asked about, with or without two unrelated sentences. There are 128 closely related prompts across four color pairs and four name pairs. Chance is 50%. Each trial compares two supplied choices. It does not require a generated answer.",
    table(
        ["Gap", "Transformer only", "Connected"],
        [
            row(
                "Two sentences" if gap else "Immediate",
                *[
                    str(sum(r[key] > 0 for r in probes if r["gap"] == gap)) + " / 64"
                    for key in ("margin", "linkedMargin")
                ],
            )
            for gap in [0, 1]
        ],
    ),
    "## Limits",
    "One run on synthetic fiction cannot establish general reasoning or a causal improvement in prose coherence. The pretrained model may have seen similar or identical examples. The development process included inspecting topic metrics before the final decoder finished. Perplexity across different tokenizations and corpora cannot measure improvement over the earlier LSTM. No blinded assessment of writing quality was performed.",
    "[Full metrics](metrics.json) · [Individual scores](losses.npz) · [Color prompts](recall.json) · [All drafts and heuristic scores](samples.json)",
    "## Generated examples",
    "The word constraint was added after inspecting [these original generations](unfiltered.json). These are unedited display outputs with the constraint applied. Both settings below use seed 17 without the two-draft review. The browser can select seed 18 when review is enabled. The display may omit a trailing unfinished sentence.",
]
for s in stories:
    text.extend(
        [
            "### " + s["prompt"],
            "**Connected** · " + s["prompt"] + s["linked"][0]["text"],
            "**Transformer only** · " + s["prompt"] + s["off"]["text"],
        ]
    )
Path("RESULTS.md").write_text("\n\n".join(text) + "\n")
