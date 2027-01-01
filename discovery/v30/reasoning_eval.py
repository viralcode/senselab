"""Fixed extra probe set, separate from the previously inspected challenge."""
import json, subprocess
from build import ROOT, load
from evaluate import tasks, check, STEPS, ENDS
from instruction_data import corpus

unseen = [
    "save the entries strictly above zero",
    "eliminate any zeros from the data",
    "read the list from back to front",
    "deduplicate while retaining the initial ordering",
    "rank the items from small to large",
    "rank them from large to small",
    "give me twice the original numbers",
    "multiply each integer by itself",
    "replace each entry with its unsigned magnitude",
    "limit the result to its initial three entries",
    "let zero stay but discard every negative",
    "make each element three times as large",
    "add these together",
    "count how many separate values occur",
    "report the lowest remaining entry",
    "report the highest remaining entry",
    "count entries that are multiples of two",
    "reverse everything that remains",
]


def main(extension=None):
    from semantic_data import training_pairs
    from byte_data import TASKS

    known = {q.lower() for q, _, _ in corpus()} | {
        q.lower() for q, _ in training_pairs()[0]
    }
    known.update(q.lower() for t in TASKS.values() for q in t[0].split("|"))
    assert known.isdisjoint(unseen)
    paraphrase = dict(zip([q for q, _ in STEPS + ENDS], unseen, strict=True))
    groups = {k: {} for k in ["wording", "reverse_order", "combined", "longer"]}
    for s, y in tasks(9431):
        a = s.split(" then ")
        b = [paraphrase[q] for q in a]
        groups["wording"][" then ".join(b)] = y
        groups["reverse_order"][" after ".join(a[::-1])] = y
        groups["combined"][" after ".join(b[::-1])] = y
        if len(a) == 5:
            groups["longer"][" after ".join(a[::-1])] = y
    prompts = list(dict.fromkeys(q for g in groups.values() for q in g))
    js = """const {meta, prompts}=JSON.parse(require('fs').readFileSync(0));
    const {firstDraft}=require('./compose'),writer=require('./writer');
    const nets=[writer({...meta,semantic:null,bytes:null}),writer({...meta,bytes:null}),writer(meta)];
    console.log(JSON.stringify(prompts.map(q=>nets.map(net=>firstDraft(net,q)?.code||''))))"""
    meta = load()
    if extension is not None:
        meta["bytes"] = extension
    data = json.dumps(dict(meta=meta, prompts=prompts)).encode()
    results = dict(
        zip(
            prompts,
            json.loads(
                subprocess.check_output(["node", "-e", js], input=data, cwd=ROOT)
            ),
            strict=True,
        )
    )
    out = {}
    for key, group in groups.items():
        scores = [[check(code, y) for code in results[q]] for q, y in group.items()]
        out[key] = dict(
            total=len(group),
            previous=sum(a == "pass" for a, b, c in scores),
            recurrent=sum(b == "pass" for a, b, c in scores),
            current=sum(c == "pass" for a, b, c in scores),
            regressions=sum(b == "pass" and c != "pass" for a, b, c in scores),
        )
    print(out)
    if extension is not None:
        return out
    (ROOT / "reasoning.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
