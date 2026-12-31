"""Finite-difference checks, including a derivative through another passage."""

import numpy as np
import torch

from base import load
from memory import Network, likelihood

torch.manual_seed(141)
m = Network(5).double()
idx = torch.tensor([[2, 3]])
features = torch.rand(1, 2, 7, dtype=torch.float64)
mask = torch.ones(1, 2, dtype=torch.float64)


def value(mix):
    return m.gates(idx, features, mask, mix)[0, 0]


for mix in [0.35, 0.0]:
    m.zero_grad(set_to_none=True)
    value(mix).backward()
    grad = m.local.weight.grad.to_dense()
    for row in (2, 3, 4):
        bound = int(grad[row, :28].abs().argmax())
        with torch.no_grad():
            v = m.local.weight[row, bound]
            v += 1e-6
            high = value(mix)
            v -= 2e-6
            low = value(mix)
            v += 1e-6
        actual = grad[row, bound].item()
        assert abs(actual - (high - low).item() / 2e-6) < 1e-8
        assert bool(abs(actual) > 1e-8) == (row == 2 or (row == 3 and mix > 0))
        print("mix", mix, "row", row, "gradient", actual)
m = load()
with torch.no_grad():
    x = torch.tensor(np.load("tokens.npz")["test"][:2], dtype=torch.long)
    full = m.logprobs(m.states(x[:, :-1]))
    assert torch.allclose(full.exp().sum(1), torch.ones(len(full)), atol=2e-6)
    err = (likelihood(m, x) - full.gather(1, x[:, 1:].reshape(-1, 1)).flatten()).abs().max().item()
    assert err < 1e-4
    print("maximum log probability error", err)
