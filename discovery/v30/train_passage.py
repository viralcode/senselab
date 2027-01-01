"""Budgeted trials for the SenseLab recurrent passage reader. No pretrained weights."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from passage_data import CONFIG, examples, features, load, vocab_for


def encode(rows, vocab, device):
    v = {token: i for i, token in enumerate(vocab)}
    n = len(rows)
    size = CONFIG["maxWords"] + 1
    a = np.zeros((n, size, 48), dtype=np.float32)
    context = np.zeros((n, size), dtype=np.int64)
    questions = np.zeros((n, 24), dtype=np.int64)
    labels = np.zeros((n, 2), dtype=np.int64)
    for i, (q, t, lo, hi) in enumerate(rows):
        query, words, x = features(q, t)
        a[i, 1 : len(t) + 1] = x
        context[i, 0] = 2
        context[i, 1 : len(t) + 1] = [v.get(s, 1) for s in words]
        questions[i, : min(24, len(query))] = [v.get(s, 1) for s in query[:24]]
        labels[i] = [lo, hi]
    return tuple(
        torch.from_numpy(t).to(device) for t in (a, context, questions, labels)
    )


class PassageReader(nn.Module):
    def __init__(self, vocab, width):
        super().__init__()
        self.emb = nn.Embedding(len(vocab), 16, padding_idx=0)
        self.left = nn.GRU(80, width, batch_first=True)
        self.right = nn.GRU(80, width, batch_first=True)
        self.mix = nn.Linear(2 * width, 48)
        self.emit = nn.Linear(48, 2)
        self.dropout = nn.Dropout(0.14)

    def forward(self, x, words, q):
        prompt = self.emb(q).sum(1) / (q != 0).sum(1, keepdim=True).clamp(min=1).sqrt()
        inp = torch.cat(
            (
                x,
                self.dropout(self.emb(words)),
                self.dropout(prompt)[:, None, :].expand(-1, words.size(1), -1),
            ),
            2,
        )
        keep = words != 0
        idx = (
            keep.sum(1, keepdim=True) - 1 - torch.arange(words.size(1), device=x.device)
        ).clamp(min=0)
        batch = torch.arange(len(x), device=x.device)[:, None]
        left, _ = self.left(inp)
        right, _ = self.right(inp[batch, idx])
        z = self.dropout(torch.cat((left, right[batch, idx]), 2))
        return (
            self.emit(torch.tanh(self.mix(z)))
            .transpose(1, 2)
            .masked_fill(~keep[:, None, :], -1e4)
        )


@torch.no_grad()
def score(model, data):
    model.eval()
    pred = []
    for i in range(0, len(data[0]), 256):
        p = model(*(x[i : i + 256] for x in data[:-1]))
        pred.append(p.argmax(-1))
    pred = torch.cat(pred)
    y = data[-1]
    has = y[:, 0] > 0
    correct = (pred == y).all(-1)
    em = float(correct[has].float().mean())
    no = float(correct[~has].float().mean())
    return dict(
        span=round(em, 5), empty=round(no, 5), utility=round(0.75 * em + 0.25 * no, 5)
    )


def export(net, vocab, args, trial):
    weights = {}
    for key, t in net.state_dict().items():
        name = re.sub(r"\.(weight|bias)_(ih|hh)_l0", r".cell.\2.\1", key)
        scale = max(1e-9, float(t.abs().max()) / 127)
        weights[name] = [
            scale,
            base64.b64encode(
                (t / scale).round().to(torch.int8).cpu().numpy().tobytes()
            ).decode(),
        ]
    return dict(
        version=1,
        **CONFIG,
        width=trial["width"],
        parameters=sum(p.numel() for p in net.parameters()),
        vocab=vocab,
        training=trial,
        weights=weights
    )


def fit(train, val, device, args, width, seed, n, vocab):
    torch.manual_seed(seed)
    net = PassageReader(vocab, width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.01)
    best = None
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        net.train()
        if epoch == args.epochs * 2 // 3 + 1:
            optimizer.param_groups[0]["lr"] *= 0.35
        for ids in torch.randperm(n, device=device).split(128):
            a, c, q, y = (x[ids] for x in train)
            logits = net(a, c, q)
            # Without balancing, early trials often predict only the empty span.
            sample_loss = F.cross_entropy(
                logits.flatten(0, 1), y.flatten(), reduction="none"
            )
            loss = (sample_loss * (1.0 - 0.44 * (y.flatten() == 0).float())).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
        metrics = score(net, val)
        if best is None or metrics["utility"] > best["training"]["utility"]:
            best = export(
                net,
                vocab,
                args,
                dict(seed=seed, width=width, rows=n, epoch=epoch, **metrics),
            )
        if epoch in [1, 3, args.epochs]:
            print(
                "progress",
                n,
                width,
                seed,
                epoch,
                round(float(loss.detach()), 4),
                metrics,
                round(time.monotonic() - start, 1),
                flush=True,
            )
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--trials",
        default="2048:32:307,8192:32:307,16384:48:307,16384:64:819,32768:64:307",
    )
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--validation", type=int, default=1536)
    args = p.parse_args()
    torch.set_num_threads(4)
    trials = [tuple(map(int, t.split(":"))) for t in args.trials.split(",")]
    args.out.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda":
        print("CUDA", torch.cuda.get_device_name(), torch.__version__, flush=True)
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    articles = load(args.data, "train")
    training = examples(articles[32:], max(t[0] for t in trials), 307)
    val = examples(articles[:32], args.validation, 308)
    assert len(val) == args.validation and len(training) == max(t[0] for t in trials)
    print("Prepared", len(training), "training", len(val), "validation", flush=True)
    summaries = []
    exported = None
    for n in sorted(set(t[0] for t in trials)):
        vocab = vocab_for(training[:n])
        a = encode(training[:n], vocab, args.device)
        b = encode(val, vocab, args.device)
        for rows, width, seed in trials:
            if rows != n:
                continue
            result = fit(a, b, args.device, args, width, seed, n, vocab)
            trial = result["training"]
            summaries.append(trial)
            if exported is None or trial["utility"] > exported["training"]["utility"]:
                exported = result
                payload = (json.dumps(result, separators=(",", ":")) + "\n").encode()
                (args.out / "passage.json").write_bytes(payload)
            report = dict(
                validation=len(val),
                trials=summaries,
                choice=exported["training"],
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            (args.out / "trials.json").write_text(json.dumps(report, indent=2) + "\n")
            print("trial", trial, flush=True)
    print("complete", report["sha256"], flush=True)


if __name__ == "__main__":
    main()
