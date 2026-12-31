"""Relearn communication and projection with multi-positive neighborhoods.
Uses target-entity IDs as a noisy learning signal. No relation IDs.
"""

from baseline import unpack, Memory, W, np, torch, json, Path
from train import nn, F, inputs, pack


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(160, 80)
        self.proj = nn.Linear(160, 80)

    def forward(self, z, peers, weights):
        a = weights.square()
        a = a / (0.08 + a.sum(1, keepdim=True))
        msg = ((peers - z[:, None, :]) * a.unsqueeze(-1)).sum(1)
        gate = torch.sigmoid(self.mix(torch.cat([z, msg], dim=-1)))
        local = z + gate * msg
        return F.normalize(
            self.proj(torch.cat([local, torch.tanh(6 * local) * 0.2], dim=-1)), dim=-1
        )


if __name__ == "__main__":
    torch.manual_seed(350)
    net = Refine()
    data = inputs("learn")
    z = unpack("encoder", Memory(True)).infer(data)
    nbr, w = data[2:]
    labels = torch.tensor(json.load(open(W / "target.json")))
    pool = torch.where(labels.bincount()[labels] >= 2)[0]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    print("rows with peers", len(pool))
    for epoch in range(8):
        total = 0
        # Pack up to four examples per target to retain multiple positives per batch.
        shuffle = pool[torch.randperm(len(pool))]
        group = shuffle[labels[shuffle].argsort(stable=True)]
        start = torch.where(
            torch.cat([torch.tensor([True]), labels[group][1:] != labels[group][:-1]])
        )[0]
        idx = (start[:, None] + torch.arange(4)).minimum(
            torch.cat([start[1:], torch.tensor([len(group)])])[:, None] - 1
        )
        for g in torch.randperm(len(idx)).split(128):
            b = group[idx[g]].flatten().unique()
            src = F.dropout(z, p=0.14, training=True)
            q = net(src[b], src[nbr[b]], w[b])
            sim = (q @ q.T) / 0.10
            same = labels[b, None] == labels[b][None, :]
            same.fill_diagonal_(False)
            prob = F.log_softmax(
                sim.masked_fill(torch.eye(len(b), dtype=torch.bool), -1e4), 1
            )
            loss = (-(same * prob).sum(1) / same.sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(g)
        print(epoch + 1, total / len(idx), flush=True)
    z0 = z[:6].clone().requires_grad_()
    a = net(z0[:1], z0[1:][None], torch.ones(1, 5))
    norms = torch.autograd.grad(a[0, 0], z0)[0].norm(dim=1)
    print("gradient norms", norms.tolist())
    assert (norms > 0).all()
    Path("next/refine.js").write_text(
        "globalThis.refineWeights="
        + json.dumps(
            {k: pack(v) for k, v in net.state_dict().items()}, separators=(",", ":")
        )
        + ";\n"
    )
