"""Exercise gradients and verify the portable weight and dataset shapes."""

import base64, json, gzip
from text import Network, torch, norm, ROOT, CORPUS


def check():
    torch.manual_seed(44)
    m = Network(5, 3, torch.tensor([[0, 1, 2], [1, 0, 2], [2, 1, 0]]))
    for detach in [False, True]:
        m.zero_grad()
        x = norm(torch.randn(1, 64))
        m.linked(x, torch.tensor([0]), detach=detach)[0, 0].backward()
        g = m.memory.weight.grad.to_dense()
        assert g[0].abs().sum() > 0 and g[0, -2:].abs().min() > 0
        assert (g[1:].abs().sum() == 0).item() == detach
    w = json.load(gzip.open(ROOT / "weights.gz"))
    rows = json.load(gzip.open(CORPUS / "passages.json.gz"))
    assert len(rows) == 72296 and len(set(t[0] for t in rows)) == 22
    assert len(w["topics"]) == 32 and len(w["vocab"]) == 24576
    for field, length in [("memory", len(rows)), ("words", len(w["vocab"]))]:
        assert len(base64.b64decode(w[field])) == 64 * length
    for layer in w["layers"].values():
        assert len(base64.b64decode(layer["data"])) == __import__("math").prod(
            layer["shape"]
        )
    print("Reciprocal gradients, detached control and portable data checks passed.")


if __name__ == "__main__":
    check()
