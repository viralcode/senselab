"""Desktop behavior checks. Compare a validated AST and use only mocked calls."""
import ast, json, subprocess
from unittest.mock import Mock
from build import ROOT, load

scripts = {
    "write a program that opens google": [
        ("webbrowser.open", "https://www.google.com/")
    ],
    "launch github.com in a fresh tab": [
        ("webbrowser.open_new_tab", "https://github.com/")
    ],
    "visit www.python.org in a new window": [
        ("webbrowser.open_new", "https://www.python.org/")
    ],
    "please bring up Wikipedia in my browser": [
        ("webbrowser.open", "https://www.wikipedia.org/")
    ],
    "navigate to https://Docs.example.org/A;b?Q=abc&n=4#top": [
        ("webbrowser.open", "https://docs.example.org/A;b?Q=abc&n=4#top")
    ],
    "open https://example.io/help then wait 7 seconds then open youtube in a new tab": [
        ("webbrowser.open", "https://example.io/help"),
        ("time.sleep", 7),
        ("webbrowser.open_new_tab", "https://www.youtube.com/"),
    ],
    "pause for 2.5 seconds": [("time.sleep", 2.5)],
    "print the working directory": [("os.getcwd",)],
    "show me what files are in this folder": [("os.listdir",)],
    "show my operating system": [("platform.system",)],
    "print the version of python I am using": [("platform.python_version",)],
    "show today's date": [("datetime.date.today",)],
    "show me today's date and time": [("datetime.datetime.now",)],
    "show the hostname": [("socket.gethostname",)],
    "tell me how many cpus I have": [("os.cpu_count",)],
}
messages = {
    "print Google": "Google",
    'print "open google"': "open google",
    "write a program to print hello world": "hello world",
    'print "https://example.org"': "https://example.org",
}
reject = [
    "open a website",
    "open notes.txt",
    "open file:///tmp/notes",
    "open javascript:alert(1)",
    "open https://user@example.org",
    "open google and github",
    "download google",
    "open netflix and play a movie",
    "open google and search for senselab",
    "do not open google",
    "write a program that paints clouds",
    "write a program that edits a video",
    "write a program that records audio",
    "write a program that sends an email",
    "write a program that turns on the lights",
    "write a program that generates a qr code",
    "write a program that plays chess",
    "write a program to open my photos",
    "write a program that opens chrome",
    "write a program that opens google maps",
]
qs = list(scripts) + list(messages) + reject
js = """
const {meta,qs}=JSON.parse(require('node:fs').readFileSync(0));
const {firstDraft}=require('./compose');
const net=require('./writer')(meta);
const starter=require('./fit.cjs')(net);
console.log(JSON.stringify([[],starter].map(mem=>qs.map(q=>firstDraft(net,q,mem)))));
"""


def check_script(code, calls):
    expected = []
    modules = {}
    for path, *args in calls:
        name = path.split(".")[0]
        modules[name] = Mock()
        expected.append("import " + name)
        expr = path + "(" + ", ".join(map(repr, args)) + ")"
        expected.append(expr if args else "print(" + expr + ")")
    want = ast.parse("\n".join(expected))
    tree = ast.parse(code)
    assert ast.dump(tree) == ast.dump(want), code
    output = Mock()
    env = {
        "__builtins__": {"__import__": lambda name, *a: modules[name], "print": output}
    }
    exec(compile(tree, "checked", "exec"), env)
    for path, *args in calls:
        name, *attrs = path.split(".")
        f = modules[name]
        for a in attrs:
            f = getattr(f, a)
        f.assert_any_call(*args)
        if not args:
            output.assert_any_call(f.return_value)


rows = json.loads(
    subprocess.check_output(
        ["node", "-e", js],
        cwd=ROOT,
        input=json.dumps(dict(meta=load(), qs=qs)).encode(),
    )
)
for results in rows:
    for q, r in zip(qs, results, strict=True):
        if q in scripts:
            assert r and r.get("desktop"), (q, r)
            check_script(r["code"], scripts[q])
        elif q in messages:
            assert (
                r
                and r.get("literal")
                and r["code"].strip() == "print(" + json.dumps(messages[q]) + ")"
            ), (q, r)
        else:
            assert r and r.get("reason") and not r.get("code"), (q, r)
print(
    len(scripts),
    "desktop scripts,",
    len(messages),
    "messages,",
    len(reject),
    "abstentions checked with and without lessons",
)
