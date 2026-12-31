"""Matched synthetic source-voting baselines and an intervention on the simulator."""

from beliefs import samples, Vote, graph, torch, json, HERE


def run():
    p, v = samples(2000, 762)
    model = Vote.load()

    def score(r):
        a = graph(v)
        valid = v >= 0
        w = model.tune(r, v)
        seen = a.clamp(min=0)
        result = {}
        for name, z in [
            ("majority", seen.sum(-1)),
            ("max_reliability", r),
            ("weighted", (seen @ r[..., None]).squeeze(-1)),
            ("log_odds", (seen @ torch.logit(r)[..., None]).squeeze(-1)),
            ("graph", model(w, r, a)),
        ]:
            z = z.masked_fill(~valid, -100)
            guess = v[torch.arange(len(v)), z.argmax(-1)]
            result[name] = int((guess == 0).sum())
        return result

    return dict(
        n=len(v),
        reported=score(p),
        uniform=score(torch.full_like(p, 0.8)),
        inverted=score(1.5 - p),
    )


if __name__ == "__main__":
    results = run()
    print(results)
    (HERE / "controls.json").write_text(json.dumps(results, indent=2) + "\n")
