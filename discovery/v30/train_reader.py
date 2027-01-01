"""Train a little bidirectional span tagger on generated statements, questions and omissions."""
import base64
import json
from pathlib import Path
import random
import re
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
torch.manual_seed(3102)
torch.set_num_threads(4)
rng = random.Random(3102)
pick = rng.choice
pairs = set()
for _ in range(90):
    a = pick(["Ben", "Aditi", "Ella Jones", "Nico Ray", "Min", "Arlo"])
    b = pick(
        [
            "a train",
            "the festival",
            "the new building",
            "a bridge",
            "the little robot",
            "the program",
        ]
    )
    c = pick(["Bern", "New York", "Cape Town", "Austin", "South Park", "Mumbai"])
    t = pick(
        [
            "on Monday",
            "on Tuesday morning",
            "in 1981",
            "at 5 pm",
            "at noon",
            "on May 12",
            "in July",
            "tomorrow",
            "on Saturday",
            "at 8:30",
        ]
    )
    v, verb = pick(
        [
            ("designed", "design"),
            ("built", "build"),
            ("led", "lead"),
            ("created", "create"),
            ("started", "start"),
            ("organized", "organize"),
        ]
    )
    where = pick(["in", "at", "near"]) + " " + c
    time = t.split(" ", 1)[-1]
    event = pick(
        ["The race", "The concert", "Our trip", "Project Cedar", "The next meeting"]
    )
    what = pick(["pilot", "leader", "owner", "director"])
    verb2, base = pick(
        [("opens", "open"), ("starts", "start"), ("ends", "end"), ("begins", "begin")]
    )
    # Omit place and time independently. The empty answer is a negative.
    for i in range(4):
        place = where if i % 2 else ""
        when = t if i // 2 else ""
        end = " ".join((place, when) if rng.random() < 0.5 else (when, place))
        sentence = " ".join(f"{a} {v} {b} {end}".split())
        second = " ".join(f"{event} {verb2} {end}".split())
        pairs.update(
            [
                (f"Who {v} {b}", sentence, a),
                (f"What did {a} {verb}", sentence, b),
                (f"Where did {a} {verb} {b}", sentence, c if place else ""),
                (f"When did {a} {verb} {b}", sentence, time if when else ""),
                (f"When does {event} {base}", second, time if when else ""),
                (f"Where does {event} {base}", second, c if place else ""),
                (f"Who {verb2} {event}", second, ""),
            ]
        )
        if _ % 3 == 0:
            pairs.update(
                [
                    ("Where", sentence, c if place else ""),
                    ("When", sentence, time if when else ""),
                    (f"Where did {a} {verb} it", sentence, c if place else ""),
                    (f"When did {a} {verb} it", sentence, time if when else ""),
                    (f"Who {v} it", sentence, a),
                    ("Where", second, c if place else ""),
                    ("When", second, time if when else ""),
                ]
            )
    pairs.update(
        [
            (f"Who is the {what}", f"The {what} is {a}", a),
            (f"Who is the {what}", f"{a} is the {what}", a),
            (f"Where does {a} live", f"{a} lives in {c}", c),
            (f"Where is {event}", f"{event} is in {c} {t}", c),
            (f"When is {event}", f"{event} is in {c} {t}", time),
            (f"Who will lead {event}", f"{a} will lead {event} in {c}", a),
            (f"Where is the {what}", f"The {what} is {a}", ""),
            (f"When did {a} move", f"{a} moved to {c}", ""),
            (f"Who {v} {b}", f"{b.capitalize()} was {v} by {a}", a),
            (f"Where was {b} {v}", f"In {c} {b} was {v}", c),
            (f"When was {b} {v}", f"In {c} {b} was {v} {t}", time),
            (f"Who {v} {b}", f"{b.capitalize()} was {v} by {a} in {c}", a),
            (f"Where was {b} {v}", f"{b.capitalize()} was {v} by {a} in {c}", c),
            (f"Where was {b} {v}", f"{b.capitalize()} was {v} by {a}", ""),
            (f"Where did {a} {verb} {b}", f"In {c} {a} {v} {b}", c),
            (f"Who {v} {b}", f"In {c} {a} {v} {b}", a),
        ]
    )
pairs = sorted(pairs)
# Use the exact browser features at training time.
encoded = json.loads(
    subprocess.check_output(
        [
            "node",
            "-e",
            """
const {chatReaderInput}=require('./chat_tools');
const rows=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
console.log(JSON.stringify(rows.map(([q,s])=>chatReaderInput(q,s).features)));
""",
        ],
        input=json.dumps(pairs),
        cwd=ROOT,
        text=True,
    )
)
lengths = torch.tensor([len(row) for row in encoded])
max_len = int(lengths.max())
x = torch.zeros(len(pairs), max_len, 16)
y = torch.zeros(len(pairs), max_len, dtype=torch.long)
for i, ((q, s, ans), row) in enumerate(zip(pairs, encoded)):
    assert len(row) == len(s.split())
    x[i, : len(row)] = torch.tensor(row)
    if ans:
        start = len(s[: s.index(ans)].split())
        y[i, start : start + len(ans.split())] = 1

valid = torch.arange(max_len)[None, :] < lengths[:, None]
reverse = (lengths[:, None] - 1 - torch.arange(max_len)[None, :]).clamp_min(0)
batch = torch.arange(len(pairs))[:, None]


class Tagger(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.GRU(16, 24, batch_first=True)
        self.right = nn.GRU(16, 24, batch_first=True)
        self.score = nn.Linear(48, 2)

    def forward(self):
        left, _ = self.left(x)
        right, _ = self.right(x[batch, reverse])
        both = torch.cat((left, right[batch, reverse]), 2)
        return self.score(both)


model = Tagger()
opt = torch.optim.AdamW(model.parameters(), lr=0.025)
for epoch in range(170):
    scores = model()
    loss = F.cross_entropy(scores[valid], y[valid], weight=torch.tensor([1.0, 2.0]))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 40 == 0:
        err = int(((scores.argmax(-1) != y) & valid).any(1).sum())
        print("epoch", epoch, "pairs", len(pairs), "errors", err, flush=True)
params = {}
for key, t in model.state_dict().items():
    name = re.sub(r"\.(weight|bias)_(ih|hh)_l0", r".cell.\2.\1", key)
    scale = max(1e-9, float(t.abs().max()) / 127)
    params[name] = [
        scale,
        base64.b64encode((t / scale).round().to(torch.int8).numpy().tobytes()).decode(),
    ]
out = dict(
    parameters=sum(p.numel() for p in model.parameters()),
    rows=len(pairs),
    weights=params,
)
print(out["parameters"], "parameters")
(ROOT / "reader.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
