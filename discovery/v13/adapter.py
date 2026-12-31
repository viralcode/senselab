"""A small optional low-rank cross-attention update for copying selected evidence."""

from language import HERE, W, torch, json, AutoModelForSeq2SeqLM, AutoTokenizer
from torch import nn
import random, time
from safetensors.torch import save_file, load_file


class Delta(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 8, bias=False)
        self.b = nn.Linear(8, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


def attach(net, fit=False):
    net.requires_grad_(False)
    for block in net.decoder.block:
        cross = block.layer[1].EncDecAttention
        for field in ["q", "v"]:
            setattr(cross, field, Delta(getattr(cross, field)))
    if not fit:
        weights = load_file(HERE / "decoder.safetensors")
        with torch.no_grad():
            for k, p in net.named_parameters():
                if p.requires_grad:
                    p.copy_(weights.pop(k))
        assert not weights
        net.requires_grad_(False)
    return net.eval()


def corpus():
    from memory import prompt

    rng = random.Random(8321)
    rows = [
        r for g in json.loads((W / "train_wiki.json").read_text()).values() for r in g
    ]
    rng.shuffle(rows)
    pairs = []
    for j, r in enumerate(rows):

        def endpoint(name):
            return " ".join(r["tokens"][i] for i in r[name][2][0])

        h = endpoint("h")
        t = endpoint("t")
        if len(h) > 34 or len(t) > 34 or len(h) < 3 or not t.strip():
            continue
        if j % 3 == 0:
            t = str(rng.randint(1000, 9999))
            q = "What number belongs to " + h + "?"
            alt = "Which number is associated with " + h + "?"
        elif j % 3 == 1:
            q = "What is linked to " + h + "?"
            alt = "Which item is connected to " + h + "?"
        else:
            q = "Which name is on file for " + h + "?"
            alt = "What name was recorded for " + h + "?"
        pairs.append((q, alt, t))
        if len(pairs) == 1024:
            break
    data = []
    for q, alt, t in pairs:
        notes = [dict(question=q, answer=t)]
        if rng.random() < 0.4:
            notes.extend(dict(question=u, answer=a) for u, _, a in rng.sample(pairs, 2))
        data.append((prompt(alt, notes), t))
    return data


if __name__ == "__main__":
    torch.manual_seed(280)
    tok = AutoTokenizer.from_pretrained(W / "flan", local_files_only=True)
    net = attach(
        AutoModelForSeq2SeqLM.from_pretrained(W / "flan", local_files_only=True), True
    )
    parameters = {k: p for k, p in net.named_parameters() if p.requires_grad}
    print("parameters", sum(v.numel() for v in parameters.values()), flush=True)
    opt = torch.optim.AdamW(parameters.values(), lr=0.001)
    data = corpus()
    start = time.time()
    for i in range(0, len(data), 16):
        ps, answers = zip(*data[i : i + 16])
        x = tok(list(ps), padding=True, return_tensors="pt")
        y = tok(list(answers), padding=True, return_tensors="pt").input_ids
        loss = net(**x, labels=y.masked_fill(y == 0, -100), use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0)
        opt.step()
        if i % 128 == 112:
            print(
                i + 16, round(loss.item(), 5), round(time.time() - start, 2), flush=True
            )
    save_file(
        {k: p.detach() for k, p in parameters.items()}, HERE / "decoder.safetensors"
    )
