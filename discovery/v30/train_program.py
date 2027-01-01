"""Prompt-to-Python translation on disjoint program structures, from random weights.
The model sees no plan, operations, parsed slots or task labels.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from program_data import TOKEN, WORD, lex, rows, mixed


def tokens(r):
    words = lex(r["q"])
    inp = ["#" if w.isdigit() else w for w in words]
    locations = [i for i, t in enumerate(inp) if t == "#"]
    py = re.findall(TOKEN, r["target"])
    assert "".join(py) == r["target"]
    out = ["<copy>" if t.startswith("$") else t for t in py] + ["<end>"]
    at = [locations[int(t[1:])] if t.startswith("$") else -1 for t in py] + [-1]
    return inp, out, at


def tensorize(samples, inp, out, device):
    input_ids = {t: i for i, t in enumerate(inp)}
    output_ids = {t: i for i, t in enumerate(out)}
    n = len(samples)
    x = np.zeros((n, 48), np.int64)
    y = np.full((n, 192), -1, np.int64)
    pointer = np.full_like(y, -1)
    for i, (words, py, p) in enumerate(samples):
        x[i, : len(words)] = [input_ids.get(k, 1) for k in words]
        y[i, : len(py)] = [output_ids[k] for k in py]
        pointer[i, : len(py)] = p
    return [torch.tensor(a, dtype=torch.long, device=device) for a in (x, y, pointer)]


class Writer(nn.Module):
    def __init__(self, vx, vy, d):
        super().__init__()
        self.words = nn.Embedding(len(vx), d, padding_idx=0)
        self.left = nn.GRU(d, d, batch_first=True)
        self.right = nn.GRU(d, d, batch_first=True)
        self.code = nn.Embedding(len(vy), d)
        self.begin = nn.Linear(2 * d, 2 * d)
        self.decoder = nn.GRU(3 * d, 2 * d, batch_first=True)
        self.query = nn.Linear(2 * d, 2 * d)
        self.mix = nn.Linear(4 * d, 2 * d)
        self.emit = nn.Linear(2 * d, len(vy))
        self.dropout = nn.Dropout(0.08)
        self.d = d

    def encode(self, x):
        # Reverse only the active prefix. Padding cannot change the question.
        a = self.dropout(self.words(x))
        length = (x != 0).sum(1)
        rev = (length[:, None] - 1 - torch.arange(x.size(1), device=x.device)).clamp(
            min=0
        )
        batch = torch.arange(len(x), device=x.device)[:, None]
        left, _ = self.left(a)
        right, _ = self.right(a[batch, rev])
        memory = torch.cat((left, right[batch, rev]), 2)
        summary = torch.cat(
            (left[batch[:, 0], length - 1], right[batch[:, 0], length - 1]), 1
        )
        h = torch.tanh(self.begin(summary))[None, :, :]
        return (memory, summary, x == 0), h

    def decode(self, input_ids, context, h):
        memory, summary, mask = context
        prev = self.code(input_ids)
        sequence = torch.cat(
            (prev, summary[:, None, :].expand(-1, prev.size(1), -1)), 2
        )
        y, h = self.decoder(sequence, h)
        links = torch.bmm(self.query(y), memory.transpose(1, 2)) / (2 * self.d) ** 0.5
        links = links.masked_fill(mask[:, None, :], -1e4)
        read = torch.bmm(links.softmax(2), memory)
        mixed = torch.tanh(self.mix(torch.cat((y, read), 2)))
        return self.emit(self.dropout(mixed)), links, h

    def forward(self, x, y, ptr):
        context, h = self.encode(x)
        ids = F.pad(y[:, :-1].clamp_min(0), (1, 0), value=1)
        z, a, _ = self.decode(ids, context, h)
        loss = F.cross_entropy(z.flatten(0, 1), y.flatten(), ignore_index=-1)
        # A single learned alignment supplies both context and copied digits.
        pointers = F.cross_entropy(
            a.flatten(0, 1), ptr.flatten(), ignore_index=-1, reduction="sum"
        )
        return loss + 0.12 * pointers / (ptr >= 0).sum().clamp_min(1)


@torch.no_grad()
def greedy(net, validation):
    net.eval()
    x, y, ptr = validation
    context, h = net.encode(x)
    token = torch.ones((len(x), 1), device=x.device, dtype=torch.long)
    valid = torch.ones(len(x), device=x.device, dtype=torch.bool)
    for i in range(y.size(1)):
        z, a, h = net.decode(token, context, h)
        token = z.argmax(2)
        valid &= (y[:, i] == -1) | (
            (token[:, 0] == y[:, i])
            & ((ptr[:, i] < 0) | (a[:, 0].argmax(1) == ptr[:, i]))
        )
    return int(valid.sum())


def quantized(net):
    tensors = {}
    for k, t in net.state_dict().items():
        name = re.sub(r"\.(weight|bias)_(ih|hh)_l0", r".cell.\2.\1", k)
        scale = max(float(t.detach().abs().max()) / 127, 1e-9)
        tensors[name] = [
            scale,
            base64.b64encode(
                (t / scale).round().to(torch.int8).cpu().numpy().tobytes()
            ).decode(),
        ]
    return tensors


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--count", type=int, default=14336)
    p.add_argument("--variation", type=int, default=0)
    p.add_argument("--validation", type=int, default=384)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=3121)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    r = random.Random(args.seed)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        print("CUDA", torch.cuda.get_device_name(), torch.__version__, flush=True)
    train = rows("train", args.count, 3120)
    if args.variation:
        train = mixed(train, args.variation)
    check = rows("validation", args.validation, 3122, novel=True)
    assert not {u["shape"] for u in train} & {u["shape"] for u in check}
    data = [tokens(row) for row in train]
    vx = ["<pad>", "<unk>"] + sorted({w for a, _, _ in data for w in a})
    vy = ["<end>", "<begin>", "<copy>"] + sorted(
        {t for _, b, _ in data for t in b if t not in ("<copy>", "<end>")}
    )
    valdata = tensorize([tokens(row) for row in check], vx, vy, args.device)
    net = Writer(vx, vy, args.width).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    batches = []
    tensors = tensorize(data, vx, vy, args.device)
    # Length buckets are only for efficiency during teacher forcing.
    for low, high in [(0, 50), (50, 87), (87, 192)]:
        ids = [i for i, (_, code, _) in enumerate(data) if low < len(code) <= high]
        if ids:
            batches.append((torch.tensor(ids, device=args.device), high))
    stats = dict(
        seed=args.seed,
        count=len(train),
        base=args.count,
        variation=args.variation,
        train_digest=hashlib.sha256(
            "".join(t["q"] + "\n" + t["code"] for t in train).encode()
        ).hexdigest(),
        shapes=len({row["shape"] for row in train if row["shape"]}),
        width=args.width,
        validation=len(check),
        parameters=sum(t.numel() for t in net.parameters()),
    )
    print(stats, len(vx), len(vy), flush=True)
    history = []
    best = -1
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        if epoch in (round(args.epochs * 0.6), round(args.epochs * 0.85)):
            opt.param_groups[0]["lr"] *= 0.44
        net.train()
        chunks = [
            (part, h)
            for ids, h in batches
            for part in ids[torch.randperm(len(ids), device=args.device)].split(128)
        ]
        r.shuffle(chunks)
        total = torch.zeros((), device=args.device)
        for idx, size in chunks:
            x, y, ptr = [a[idx] for a in tensors]
            loss = net(x, y[:, :size], ptr[:, :size])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.detach()
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            hits = greedy(net, valdata)
            record = dict(
                epoch=epoch, loss=round(total.item() / len(chunks), 6), exact=hits
            )
            history.append(record)
            print(record, "seconds", round(time.monotonic() - start, 1), flush=True)
            if hits >= best:
                best = hits
                state = dict(
                    **stats,
                    epoch=epoch,
                    lex=WORD,
                    words=vx,
                    tokens=vy,
                    weights=quantized(net)
                )
                raw = (json.dumps(state, separators=(",", ":")) + "\n").encode()
                (args.out / "program.json").write_bytes(raw)
                digest = hashlib.sha256(raw).hexdigest()
            report = dict(
                **stats,
                negative_only=sorted(
                    set(vx[2:])
                    - {
                        w
                        for (ws, _, _), row in zip(data, train)
                        if row["code"]
                        for w in ws
                    }
                ),
                epochs=args.epochs,
                progress=history,
                selected=state["epoch"],
                sha256=digest
            )
            (args.out / "program_fit.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
    print("complete", digest, flush=True)


if __name__ == "__main__":
    run()
