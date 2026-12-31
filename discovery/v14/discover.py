"""Example: python v14/discover.py --query '[Sol] works at [Zen].' < examples.txt"""

import argparse, re
from encode import Language, mask, Project, torch, json
from learner import geometry, targets, fit, cos, partition


def parse(s):
    if not re.fullmatch(r"[^\[\]]*\[[^\[\]]+\][^\[\]]*\[[^\[\]]+\][^\[\]]*", s):
        raise ValueError("Use two bracketed endpoints in each sentence.")
    ids = iter(["@first@", "@second@"])
    return mask(re.sub(r"\[[^\[\]]+\]", lambda m: next(ids), s))


def discover(lines, query):
    if not 4 <= len(lines) <= 128:
        raise ValueError("Use 4 to 128 observed sentences.")
    lm = Language()
    net = Project.read()
    a = torch.from_numpy(lm.encode([parse(s) for s in lines]))[None]
    with torch.no_grad():
        b = net(a)
    transform = geometry(a, b)
    u, v, z = transform(a, b)
    p = targets(u, v)
    out = {}
    models = {k: fit(z, p, k) for k in ["fixed", "smooth", "reciprocal"]}
    qa = torch.from_numpy(lm.encode([parse(query)]))[None]
    with torch.no_grad():
        qb = net(qa)
    q = transform(qa, qb)[2]
    for name, model in models.items():
        groups = partition(cos(model, model)[0].numpy())
        mx, ix = cos(q, model)[0, 0].max(0)
        out[name] = dict(
            nearest=lines[int(ix)],
            cosine=float(mx),
            nearest_group=int(groups[int(ix)]),
            groups={
                int(k): [line for line, g in zip(lines, groups) if g == k]
                for k in sorted(set(groups))
            },
        )
    return out


if __name__ == "__main__":
    import sys

    p = argparse.ArgumentParser()
    p.add_argument("--query", required=True)
    args = p.parse_args()
    print(
        json.dumps(
            discover([s.strip() for s in sys.stdin if s.strip()], args.query),
            indent=2,
            ensure_ascii=False,
        )
    )
