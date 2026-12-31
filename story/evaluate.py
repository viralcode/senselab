"""Matched teacher-forced evaluations on a separate validation slice."""

import json
import argparse
import math
from pathlib import Path
from transformer import torch, np, W, F, Decoder
from plan import dist, get, load
from pack import read, restore, pack


@torch.no_grad()
def main(check=False, quick=False):
    d = read()
    m = restore(d["decoder"], Decoder())
    linked = restore(d["planner"], load("linked"))
    iso = load("isolated")
    iso = restore({k: pack(v.numpy()) for k, v in iso.state_dict().items()}, iso)
    q, r, x, z, y = get("test")
    words = torch.tensor(d["meta"]["words"][1:])
    n = 256 if quick else len(q)
    rows = torch.from_numpy(np.load(W / "valid.npy")[:n].astype("int64"))
    dev = 256

    def forecast(plan):
        logits = plan(q, r, x, z)
        lifts = (logits - plan.prior)[:, 1:].clamp(-2, 4)
        lifts[q[:, 0] == 0] = 0
        return logits, lifts

    a, b = forecast(linked)
    c, e = forecast(iso)
    linked.mix = 0
    g, h = forecast(linked)
    semantic = linked.semantic(z) + linked.prior
    semantic.scatter_add_(1, q, linked.copy.expand_as(q))
    semantic[:, 0] = -100
    semantic_lift = (semantic - linked.prior)[:, 1:].clamp(-2, 4)
    semantic_lift[q[:, 0] == 0] = 0

    def topic_metrics(logits):
        ys = dist(y[dev:])
        valid = ys.sum(1) > 0
        u = logits[dev:]
        hit = (ys.gather(1, u.topk(6).indices) > 0).any(1)
        return dict(
            stories=int(valid.sum()),
            nll=F.cross_entropy(u[valid], ys[valid]).item(),
            top6_hits=int(hit.sum()),
        )

    plans = {
        "frequency": linked.prior.expand_as(a),
        "semantic": semantic,
        "isolated": c,
        "linked": a,
        "cut_edges": g,
    }
    results = {
        "step": d["step"],
        "topic": {k: topic_metrics(v) for k, v in plans.items()},
    }
    print("topic", results["topic"])
    trials = {
        f"{alpha:g}": b * alpha for alpha in (0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5)
    }

    def score(start, end, modes):
        out = {k: [] for k in modes}
        for i in range(start, end, 16):
            seq = rows[i : min(i + 16, end)]
            scores = m(seq[:, :111])[:, 47:111, :].contiguous()
            target = seq[:, 48:112]
            for k, v in modes.items():
                pred = scores.clone()
                pred[:, :, words] += v[i : i + len(seq), None, :]
                batch_loss = F.cross_entropy(
                    pred.transpose(1, 2), target, ignore_index=0, reduction="none"
                )
                out[k].append(
                    torch.stack(
                        [
                            batch_loss.double().sum(1),
                            ((pred.argmax(-1) == target) & (target > 0)).sum(1),
                            (target > 0).sum(1),
                        ],
                        -1,
                    )
                )
        return {k: torch.cat(v).numpy() for k, v in out.items()}

    def summarize(d):
        result = {}
        for k, t in d.items():
            batch_loss, h, n = t.sum(0)
            result[k] = dict(
                targets=int(n),
                nll=batch_loss / n,
                perplexity=math.exp(batch_loss / n),
                correct=int(h),
                accuracy=h / n,
            )
        return result

    results["dev"] = summarize(score(0, dev, trials))
    print("dev", results["dev"])
    # Select only positive strengths for the memory-on setting. Also report zero.
    alpha = float(
        min((k for k in trials if float(k) > 0), key=lambda k: results["dev"][k]["nll"])
    )
    print("strength", alpha)
    if quick:
        return
    results["strength"] = alpha
    out = score(
        dev,
        n,
        {
            "off": b * 0,
            "semantic": semantic_lift * alpha,
            "isolated": e * alpha,
            "linked": b * alpha,
            "cut_edges": h * alpha,
        },
    )
    results["test"] = summarize(out)
    print("test", results["test"])
    rng = np.random.default_rng(325)
    ids = rng.integers(0, n - dev, (2000, n - dev))
    results["relative_ppl_percent"] = {}
    for k in ("off", "semantic", "isolated", "cut_edges"):
        diff = out["linked"][:, 0] - out[k][:, 0]
        nt = out[k][:, 2]
        draws = 100 * np.expm1(diff[ids].sum(1) / nt[ids].sum(1))
        results["relative_ppl_percent"][k] = [
            100 * np.expm1(diff.sum() / nt.sum()),
            *np.percentile(draws, [2.5, 97.5]),
        ]
    print(results["relative_ppl_percent"])
    if check:
        target = json.load(open("metrics.json"))
        assert results["strength"] == target["strength"]
        for key in ["test", "topic", "dev"]:
            for k, s in results[key].items():
                assert abs(s["nll"] - target[key][k]["nll"]) < 0.00005
        print("All mean losses match.")
    else:
        np.savez_compressed("losses.npz", **out)
        Path("metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        Path("strength.js").write_text(f"globalThis.planStrength={alpha};\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--quick", action="store_true")
    main(**vars(a.parse_args()))
