"""Separate correction experiment. These adapted models must never score the full blind split."""

from baseline import unpack, torch, W, json, np, Path
from span import data, loss, Pointers
from train import pack
import copy


@torch.no_grad()
def predict(net, x):
    out = []
    for v in x.split(128):
        j, h, t, _ = net.eval()(v)
        # Exact best legal end per start pair, allowing either endpoint to come first.
        ends = []
        for logits in [h, t]:
            score = logits.log_softmax(-1)
            val, idx = score.cummax(-1)
            i = torch.arange(36)
            limit = torch.where(i[None, :] > i[:, None], i[None, :] - 1, 35)[
                None
            ].expand(len(v), -1, -1)
            ends.append((val.gather(-1, limit), idx.gather(-1, limit)))
        sim = j + ends[0][0] + ends[1][0].transpose(1, 2)
        p = sim.flatten(1).argmax(1)
        a, c = p // 36, p % 36
        r = torch.arange(len(v))
        out.append(torch.stack([a, ends[0][1][r, a, c], c, ends[1][1][r, c, a]], 1))
    return torch.cat(out)


if __name__ == "__main__":
    x, t, y = data("blind")
    rows = json.load(open(W / "blind.tokens.json"))
    original = unpack("next/pointers", Pointers())
    z = predict(original, x)
    js = torch.tensor([r[0][0] for r in json.load(open(W / "ranks.json"))]).reshape(
        -1, 4
    )
    print("JS and Python agree on", int((js == z).all(1).sum()), flush=True)
    assert (js == z).all()
    summary = []
    for seed in [125, 927, 236]:
        torch.manual_seed(seed)
        order = torch.randperm(len(x))
        key = lambda i: " ".join(rows[i]).lower()
        known = {key(i) for i in order[:2048]}
        q = torch.tensor([i for i in order[2048:] if key(i) not in known])
        res = {"seed": seed, "n": len(q), "original": int((z[q] == y[q]).all(1).sum())}
        for size in [32, 128, 512, 2048]:
            net = copy.deepcopy(original).train()
            opt = torch.optim.AdamW(net.parameters(), lr=0.0009, fused=True)
            support = order[:size]
            for epoch in range(5):
                for b in support[torch.randperm(size)].split(64):
                    l = loss(net, x[b], t[b], y[b])
                    opt.zero_grad()
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
                    opt.step()
            res[str(size)] = int((predict(net, x[q]) == y[q]).all(1).sum())
            if seed == 125 and size == 2048:
                Path("next/adapted.js").write_text(
                    "globalThis.adaptedWeights="
                    + json.dumps(
                        {k: pack(v) for k, v in net.state_dict().items()},
                        separators=(",", ":"),
                    )
                    + ";\n"
                )
                torch.save(q, W / "query.pt")
            print(res, flush=True)
        summary.append(res)
    Path("next/feedback.json").write_text(json.dumps(summary, indent=2) + "\n")
