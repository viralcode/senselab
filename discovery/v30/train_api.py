"""Fit a sparse instruction retriever and two shared Python call structures."""
import json, re, base64, torch
from torch import nn
from torch.nn import functional as F
from checkpoint import frozen, meta
from build import ROOT
from instruction_data import corpus

torch.manual_seed(3019)
torch.set_num_threads(3)

# Python standard library signatures, parameter types and annotated descriptions.
# Site names are resolved separately and never appear in these examples.
catalog = [
    (
        "webbrowser",
        "open",
        "url",
        "open target|opens target|launch target|launches target|navigate to target|visit target|visits target|take me to target|go to target|load target|browse to target|open the website target|open target in a browser|opens the target homepage|opens a browser and goes to target|launch the default browser and visit target|pull up target|open the url target|open the site target|navigate my browser to target|bring up target|open target website|start target",
    ),
    (
        "webbrowser",
        "open_new_tab",
        "url",
        "open target in a new tab|launch target in another tab|open a new browser tab for target|opens target in new tab|visit target in a fresh tab|go to target in a tab",
    ),
    (
        "webbrowser",
        "open_new",
        "url",
        "open target in a new window|launch target in another window|open a new browser window for target|opens target in new window|visit target in a separate window",
    ),
    (
        "time",
        "sleep",
        "seconds",
        "sleep for digit seconds|wait digit seconds|pause for digit seconds|delay by digit seconds|sleep digit seconds|wait for digit seconds|pause digit seconds|wait digit second",
    ),
    (
        "os",
        "getcwd",
        "none",
        "print current directory|show the working directory|get current folder|display current working directory|print cwd|what directory am I in|show the current folder path|print the working folder",
    ),
    (
        "os",
        "listdir",
        "none",
        "list files|list all files in the current directory|show files in current folder|display directory contents|list files here|print folder contents|list current directory contents|show all files|list the files in this folder",
    ),
    (
        "platform",
        "system",
        "none",
        "print operating system|show my operating system|detect os|display os name|print platform name|what operating system am I running|identify my os",
    ),
    (
        "platform",
        "python_version",
        "none",
        "show python version|print python interpreter version|display installed python version|what version of python|check python version|print the python version number",
    ),
    (
        "datetime",
        "date.today",
        "none",
        "print the current date|display today's date|show date today|what is the date|print today|show current date|output todays date",
    ),
    (
        "datetime",
        "datetime.now",
        "none",
        "print current date and time|display current time|print timestamp now|show the time now|print the local time|show current date and time|display today's date and time|print time and date today|show local date and time|display local datetime|what time is it",
    ),
    (
        "socket",
        "gethostname",
        "none",
        "print hostname|show computer name|display host name|print machine name|get hostname|what is my computer name",
    ),
    (
        "os",
        "cpu_count",
        "none",
        "how many cpus|tell me the number of cpu cores|count cpu cores|print cpu count|number of logical processors|show logical cpu count|how many cpu cores|print number of cpus",
    ),
]
negative = """open a file|open the file notes txt|read a file|download target|download a file from target|save target|fetch target|scrape target|open target and log in|search target for cats|search the web|launch an app|close a window|play music|send email|sends an email|create a website|build a calculator app|write a web server|draw a picture|launch a game|open a folder|opens a document|create a file|rename files|delete files|move files|find files|list files recursively|list hidden files|sort files|count files|read files|upload files|extract files|write a csv file|connect to database|open a spreadsheet|print file contents|convert a date|parse a date|change the directory|change time|open an application|turn on the camera|predict the weather|predict prices|write a chatbot|play a video|make an api|open calculator|wait digit minutes|print target title|close target|read target|do not open target|do not print text|check if target is online|open target and target|open a browser|opens website|navigate to website|open a pdf|print the weather|display a graph|make a game|set a timer|write a poem|generate an image|solve a puzzle|list files in a folder named documents|install python|display a window|create a new tab|open the door|print the device name|print a name from input|print user name|print window name|print installed browser|print current temperature|print time in seconds|opens an app|checks the weather"""
skip = set(meta["stop"]) - set("show how do python".split())
skip.update(
    "script simple short small scripts application snippet language would like give just is it runs run".split()
)


def terms(s):
    return [t for t in re.findall("[a-z]+", s.lower()) if t not in skip]


rows = [(q.replace(m, "message") if m else q, 1 if m else 0) for q, c, m in corpus()]
rows.extend(
    (q, 0)
    for q in [
        "print target",
        "print message",
        "print the text message",
        "display target",
        "output target",
        "show target",
        "print the url target",
        "print a range",
        "search for a 2d array",
        "sort rows",
        "create a while loop",
        "reverse a string",
        "print from 1 to n",
    ]
)
rows = [
    (q, y)
    for q, y in rows
    if not any(
        q.endswith(n)
        for n in negative.split("|") + ["print the current date", "list files"]
    )
]
rows.extend((q, 2) for q in negative.split("|"))
for i, (_, _, _, examples) in enumerate(catalog):
    for q in examples.split("|"):
        rows.append((q, i + 3))
        rows.append(("write a python script that " + q, i + 3))
# Names and text are variable, so fit the message class with and without slots.
rows.extend((q.replace("message", ""), y) for q, y in rows[:] if y == 1)
words = sorted(set(t for q, y in rows for t in terms(q)))
words += ["~"] * (-len(words) % 4)
x = torch.zeros(len(rows), len(words))
y = torch.tensor([y for q, y in rows])
for i, (q, _) in enumerate(rows):
    for t in terms(q):
        x[i, words.index(t)] = 1
router = nn.Linear(len(words), len(catalog) + 3)
opt = torch.optim.AdamW(router.parameters(), lr=0.09, weight_decay=0.03)
for epoch in range(300):
    loss = F.cross_entropy(router(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
# Use the learned output weights as independent evidence for copying.
print("retrieval", len(rows), int((router(x).argmax(1) != y).sum()))
# Teacher force the same positions, cumulative embeddings and history as writer.js.
tok = frozen("tokens.weight", 20)
pos = frozen("positions.weight", 32)
ctx = frozen("context.weight", 232)
out = frozen("predict.weight", 256)
bias = frozen("predict.bias")
v = len(tok)
pointers = ["MODULE", "METHOD", "ARG"]
shapes = [
    ["import", "MODULE", "\n", "\n", "MODULE", ".", "METHOD", "(", "ARG", ")", "\n"],
    [
        "import",
        "MODULE",
        "\n",
        "\n",
        "print",
        "(",
        "MODULE",
        ".",
        "METHOD",
        "(",
        ")",
        ")",
        "\n",
    ],
]
owners = []
labels = []
inputs = []
for i, seq in enumerate(shapes):
    ids = [0] * 9
    total = torch.zeros(20)
    for t, piece in enumerate(seq + ["<eos>"]):
        total = total + tok[ids[-1]]
        inputs.append(
            torch.cat([tok[ids[-9:]].flatten(), pos[t], total / (t + 1) ** 0.5])
        )
        k = (
            v + pointers.index(piece)
            if piece in pointers
            else meta["tokens"].index(piece)
        )
        ids.append(k if k < v else 0)
        labels.append(k)
        owners.append(i)
context = torch.stack(inputs) @ ctx.T
labels = torch.tensor(labels)
goal = nn.Parameter(torch.randn(len(shapes), 256) * 0.1)
# Only adjust logits for the tokens used by this small call grammar.
indices = sorted(set(labels.tolist()))
repair = nn.Linear(256, len(indices), bias=False)
opt = torch.optim.AdamW(
    [{"params": [goal], "lr": 0.12}, {"params": repair.parameters(), "lr": 0.015}]
)
for epoch in range(180):
    h = F.relu(context + goal[owners])
    z = F.pad(F.linear(h, out, bias), (0, len(pointers)))
    z[:, indices] += repair(h)
    loss = F.cross_entropy(z, labels)
    opt.zero_grad()
    loss.backward()
    opt.step()
assert torch.equal(z.argmax(1), labels)


def quantize(t):
    a = t.detach()
    scale = float(a.abs().max()) / 127
    return [
        scale,
        base64.b64encode((a / scale).round().to(torch.int8).numpy().tobytes()).decode(),
    ]


weights = {
    "route.weight": router.weight,
    "route.bias": router.bias,
    "goal": goal,
    "repair.weight": repair.weight,
}
data = dict(
    weights={k: quantize(t) for k, t in weights.items()},
    parameters=sum(t.numel() for t in weights.values()),
    rows=len(rows),
    words=words,
    skip=sorted(skip),
    indices=indices,
    catalog=[c[:3] for c in catalog],
)
print(data["parameters"])
(ROOT / "api.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
