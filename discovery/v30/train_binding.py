"""Fit numeric role weights without supplying number values or complete programs."""
import json, torch
from build import ROOT

torch.manual_seed(3040)
torch.set_num_threads(2)
roles = {
    "start": "from|start at|starts at|starting at|start with|begin at|beginning at|begins at|starting from|begin with|between|start is|initial value is|i starts at",
    "end": "to|until|through|up to|down to|stop at|stops at|stopping at|terminate at|terminates at|terminating at|end at|ending at|ends at|finish at|ending with|last value is|before|reach|reaches|and|upto",
    "step": "by|step|step by|steps of|step size|increment by|decrement by|stride|increments of|intervals of|count by|jump by|step of|jumping by",
    "divisor": "divisible by|multiple of|multiples of|divides by",
    "skip": "skip|except|omit|excluding|exclude|skipping|without",
    "other": "print|loop|times|repeat|add|minus|multiply by|power of|plus|use|display|show|return|wait|exactly",
}
pairs = []
for k, (label, phrases) in enumerate(roles.items()):
    for phrase in phrases.split("|"):
        for prefix in ["", "loop", "numbers", "please", "value", "and", "it", "then"]:
            words = (prefix + " " + phrase).split()
            pairs.append((words[-3:], k))
features = sorted(
    set(str(i) + w for words, _ in pairs for i, w in enumerate(reversed(words)))
)
x = torch.zeros(len(pairs), len(features))
for j, (words, k) in enumerate(pairs):
    for i, w in enumerate(reversed(words)):
        x[j, features.index(str(i) + w)] = 1
y = torch.tensor([k for _, k in pairs])
layer = torch.nn.Linear(len(features), len(roles))
optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1)
for _ in range(500):
    loss = torch.nn.functional.cross_entropy(layer(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
assert torch.equal(layer(x).argmax(1), y)
d = dict(
    features=features,
    roles=list(roles),
    weights=layer.weight.detach().tolist(),
    bias=layer.bias.detach().tolist(),
    rows=len(pairs),
)
print(len(pairs), sum(t.numel() for t in layer.parameters()))
(ROOT / "binding.json").write_text(json.dumps(d, separators=(",", ":")) + "\n")
