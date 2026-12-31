"""Build the result tables from actual run artifacts."""

import json
from pathlib import Path

metrics = json.load(open("metrics.json"))
all_data = metrics["all"]["modes"]
names = {
    "base": "LSTM only",
    "fixed": "Fixed memory vote",
    "shared": "Shared gate",
    "isolated": "Isolated networks",
    "linked": "Connected networks",
    "disconnect": "Connected, peer path disabled at test",
}
with open("RESULTS.md", "w") as o:

    def out(s=""):
        print(s, file=o)

    out("# Next-word prediction results\n")
    out(
        "All six settings use the same final word model. The test uses 14,480 unseen 64-word windows from 22 collections. For perplexity, each of the 912,240 predictions receives the true preceding words, with state reset at each window. The accuracy column measures only word 33 given the first 32 words. The test allows 12,288 outcomes, including a single unknown symbol. Lower perplexity means greater probability assigned to the observed next word.\n"
    )
    out("| Setting | Perplexity ↓ | Word 33 correct | Accuracy ↑ |")
    out("|---|---:|---:|---:|")
    for name, label in names.items():
        x = all_data[name]
        out(
            f"| {label} | {x['perplexity']:.3f} | {x['hits']:,} | {100 * x['midpoint_accuracy']:.2f}% |"
        )
    out()
    out(
        f"The memory index returned at least one match for {metrics['matched']:,} positions ({100 * metrics['matched'] / metrics['predictions']:.1f}%). Turning memory on changed the highest-ranked word at {metrics['changed_at_midpoint']:,} of the 14,480 midpoints. Disabling only the peer path after linked training changed {metrics['changed_disconnected']:,} midpoint decisions.\n"
    )
    out(
        "The fixed vote assigns a total of 20% probability to retrieved candidates whenever a match exists. The shared gate learns how to distribute mass using one set of parameters. Isolated networks have individual parameters and see the same routes and agreement features, but exchange no hidden activations. They still compete in a shared normalized prediction. The linked model additionally mixes hidden activations before reading out each vote. The last control keeps its trained weights and removes that mixing at inference.\n"
    )
    out("## Paired comparisons\n")
    out(
        "The table compares the linked model to each alternative. Values are percent changes, with negative values indicating lower perplexity for the linked model. Approximate 95% intervals resample whole held-out blocks within each collection 4,000 times. They are conditional on the models, split, and corpus. They do not cover training variation or other domains.\n"
    )
    out("| Compared with | Relative change | Interval |")
    out("|---|---:|---:|")
    for line in Path("comparison.log").read_text().splitlines()[2:]:
        k, point, lo, hi = line.split()
        out(f"| {names[k]} | {point} | {lo[1:-1]}% to {hi[:-1]}% |")
    out("\n## Variation across the corpus\n")
    out(
        "The Mahabharata dominates the corpus. The row for each work uses the same model, with the specified subset of test windows. Interpret small groups cautiously. See [source labels](../readings/README.md) for edition details.\n"
    )
    out("| Collection | Windows | Base perplexity | Isolated | Linked |")
    out("|---|---:|---:|---:|---:|")
    for k, g in metrics.items():
        if k == "all" or not isinstance(g, dict):
            continue
        out(
            f"| {k} | {g['windows']:,} | "
            + " | ".join(
                f"{g['modes'][name]['perplexity']:.2f}" for name in ["base", "isolated", "linked"]
            )
            + " |"
        )
    out("\n## Unedited generations\n")
    out(
        "Each model continues the same input for 24 words. Sampling uses seed 17, temperature 0.72, top 32 and the default filtering rules. These illustrative prompts were chosen during development. The results can be disjointed or closely match the corpus. The comparisons measure no factual accuracy.\n"
    )
    for item in json.load(open("samples.json")):
        out("### " + item["prompt"] + "\n")
        out("**Linked** · " + item["linked"] + "\n")
        out("**Base** · " + item["base"])
        out()

path = Path("RESULTS.md")
path.write_text(path.read_text().rstrip() + "\n")
