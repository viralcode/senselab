"""Synthetic reliability task. Indicators of evidence, no word-meaning labels."""

from baseline import np, torch, json, Path
from train import pack, nn, F
import random


def batches(seed, count):
    rng = random.Random(seed)
    x = []
    y = []
    # Bag of ordered entity-pair identifiers per expression, with missing and spurious evidence.
    for _ in range(count):
        n = rng.randint(3, 8)
        size = rng.randint(2, 10)
        noise = rng.uniform(0.03, 0.68)
        left = [set(range(i * size, (i + 1) * size)) for i in range(n)]
        right = []
        for i in range(n):
            rival = (i + rng.randrange(1, n)) % n
            pairs = set()
            for j in range(size):
                u = rng.random()
                owner = (
                    i
                    if u >= noise
                    else rival if rng.random() < 0.75 else rng.randrange(n)
                )
                if rng.random() > 0.08:
                    pairs.add(owner * size + j)
            if rng.random() < 0.15:
                pairs.update(rng.sample(sorted(left[rival]), min(2, size)))
            right.append(pairs)
        sets = left + right
        for j in range(n):
            sizes = [len(right[j] & v) for v in sets]
            for i in range(n):
                s = sizes[i]
                if not s:
                    continue
                other = [k for k in range(n * 2) if k != i and k != j + n]
                competitor = max(max(sizes[k], len(left[i] & sets[k])) for k in other)
                lo, hi = sorted([len(left[i]), len(right[j])])
                x.append(
                    [
                        min(s, 10) / 10,
                        s / lo,
                        s / hi,
                        min(competitor, 10) / 10,
                        (s - competitor) / max(hi, competitor),
                    ]
                )
                y.append(i == j)
    return torch.tensor(x), torch.tensor(y, dtype=torch.float)


if __name__ == "__main__":
    torch.manual_seed(326)
    x, y = batches(730, 6000)
    m = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 1))
    opt = torch.optim.AdamW(m.parameters(), lr=0.012, fused=True)
    print("examples", len(y))
    for epoch in range(15):
        for b in torch.randperm(len(y)).split(512):
            l = F.binary_cross_entropy_with_logits(m(x[b]).flatten(), y[b])
            opt.zero_grad()
            l.backward()
            opt.step()
    a, b = batches(517, 1000)
    with torch.no_grad():
        p = m(a).flatten().sigmoid()
        print(
            "simulation only, nonzero overlap",
            len(b),
            "bce",
            F.binary_cross_entropy(p, b).item(),
        )
        for mask in [
            a[:, 0] >= 0.2,
            (a[:, 0] >= 0.3) & (a[:, 4] > 0),
            (p >= 0.90) & (a[:, 0] >= 0.3) & (a[:, 4] > 0),
        ]:
            print(
                "correct, false, possible positives",
                int(b[mask].sum()),
                int((1 - b[mask]).sum()),
                int(b.sum()),
            )
    Path("next/trust-weights.js").write_text(
        "globalThis.trustWeights="
        + json.dumps(
            {k: pack(v) for k, v in m.state_dict().items()}, separators=(",", ":")
        )
        + ";\n"
    )
