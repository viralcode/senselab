"""Numerical parity of the browser implementation and the trained ranker."""

from baseline import unpack, torch, np, json, W
from span import Pointers, data

x, _, _ = data("blind")
m = unpack("next/pointers", Pointers())
js = json.load(open(W / "parity.json"))
hidden = []
hook = m.out.register_forward_hook(
    lambda module, args, out: hidden.append(out.detach().numpy())
)
with torch.no_grad():
    m(x[: len(js)])
hook.remove()
diff = max(abs(np.asarray(r) - v[: len(r)]).max() for r, v in zip(js, hidden[0]))
print("max raw projection difference", diff)
assert diff < 1e-4
