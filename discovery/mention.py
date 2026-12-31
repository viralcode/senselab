"""Learn to select two mentions using span labels only."""

from train import nn, torch, F, np, pack, json, Path, W


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8192, 40, padding_idx=0)
        self.a = nn.Conv1d(40, 48, 5, padding=2)
        self.b = nn.Conv1d(48, 48, 5, padding=2)
        self.c = nn.Conv1d(48, 48, 5, padding=2)
        self.out = nn.Linear(48, 5)

    def forward(self, x):
        mask = (x[:, :, 0] > 0).unsqueeze(1)
        h = self.emb(x).sum(2).transpose(1, 2) * 0.35
        for layer in [self.a, self.b, self.c]:
            h = F.dropout(F.relu(layer(h)), 0.12, self.training) * mask
        return self.out(h.transpose(1, 2))


def inputs(k):
    return torch.from_numpy(
        np.fromfile(W / (k + ".mentions"), "H").reshape(-1, 36, 5)
    ).long()


if __name__ == "__main__":
    torch.manual_seed(682)
    x = inputs("learn")
    y = torch.full(x.shape[:2], -100, dtype=torch.long)
    y[x[:, :, 0] != 0] = torch.from_numpy(np.fromfile(W / "learn.tags", "B")).long()
    print("supervised tokens", int((y >= 0).sum()), "labels", y[y >= 0].bincount())
    net = Finder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, fused=True)
    for epoch in range(7):
        opt.param_groups[0]["lr"] = [
            0.004,
            0.003,
            0.0025,
            0.002,
            0.0015,
            0.001,
            0.0007,
        ][epoch]
        total = 0
        for b in torch.randperm(len(x)).split(224):
            z = net(x[b])
            loss = F.cross_entropy(
                z.flatten(0, 1),
                y[b].flatten(),
                weight=torch.tensor([1.0, 3.0, 2.0, 3.0, 2.0]),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += float(loss.detach()) * len(b)
        print(
            "epoch",
            epoch + 1,
            "mean weighted training loss",
            round(total / len(x), 6),
            flush=True,
        )
    Path("finder.js").write_text(
        "globalThis.mentionWeights="
        + json.dumps(
            {k: pack(v) for k, v in net.state_dict().items()}, separators=(",", ":")
        )
        + ";\n"
    )
    with torch.no_grad():
        net.eval()
        z = torch.cat([net(v) for v in inputs("blind").split(256)])
        z.numpy().tofile(W / "predicted.logits")
