"""Build a local web directory and optionally an offline edition."""

import re
import sys
from pathlib import Path


def substitute(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


app = Path("../app.js").read_text()
app = (
    app[: app.index("examples =")]
    + """examples = storyFacts.prompts;
"""
    + app[app.index("let model,") :]
)
app = substitute(
    app,
    "model = storyModel(globalThis.storyWeights, makeRouter);",
    "model = storyFacts.create(globalThis.storyWeights, storyModel, makeRouter);\n  storyFacts.setup();",
)
app = substitute(
    app, "function display(o) {", "function display(o) {\n  storyFacts.report(o);"
)
app = substitute(
    app,
    "const it = writer.draft(prompt, { seed:",
    'const it = writer.draft(prompt, { facts: $("facts").checked, seed:',
)
app = substitute(
    app, "function preview() {", "function preview() {\n  storyFacts.draw();"
)
app = app.replace("senseStoryNote1", "senseStoryNote2")
app = app.replace("The Transformer is writing alone.", "No topic bias is applied.")
Path("screen.js").write_text(app)
html = Path("../index.html").read_text()
html = substitute(
    html,
    "Lily found a little bird with a broken wing.",
    "Mia had a green kite. Leo had a red kite. Mia gave her kite to Noah. Noah's kite was",
)
html = html.replace("Story writer", "Story memory").replace(
    "Sense Lab 09", "Sense Lab 10"
)
html = substitute(
    html,
    "Write an opening in English. See how eight connected memories guide\n            a small Transformer as it continues your story.",
    "Change a name, a color or a handoff. Check what the networks remember, then continue the story.",
)
html = html.replace('id="prompt" rows="3"', 'id="prompt" rows="4"')
html = substitute(
    html,
    '<div class="controls">',
    """<label class="toggle"><span>Track ownership<small>Follow colors through handoffs and updates.</small></span><input id="facts" type="checkbox" checked></label>
          <div class="controls">""",
)
html = substitute(
    html,
    '<div class="stack">',
    """<div class="stack">
        <div class="panel result" aria-live="polite">
         <div class="caps">Ownership memory</div>
         <h2><span id="swatch" hidden></span><span id="answer">Reading…</span></h2>
         <p id="bindingInfo"></p>
         <details id="explain"><summary>Show memory changes</summary><ol id="trace"></ol></details>
         <small id="effect"></small>
        </div>""",
)
html = (
    html.replace('id="review" checked', 'id="review"')
    .replace("Connected memories", "Story topics")
    .replace("Memory activity", "Predicted topics")
    .replace('id="length">', 'id="length">')
)
html = substitute(
    html,
    "</style>",
    """ .result{background:#e7efe7}
.result h2{font-size:35px;display:flex;align-items:center;gap:12px;margin:2px 0 0}
#swatch{height:24px;width:24px;display:inline-block;border-radius:50%;box-shadow:inset 0 0 0 1px #142c3020,0 0 0 3px #fff}
.result details{margin-top:11px}
#bindingInfo{font-size:14px}
#trace{padding-left:21px}
#trace li{margin-bottom:9px}
#effect:not(:empty){margin-top:12px}
@media(max-width:780px){.intro{padding:16px 0}.intro h1{font-size:39px}.form{gap:11px}.panel{padding:16px}textarea{font-size:16px}.toggle small{font-size:12px}}
</style>""",
)
html = html[: html.index('<script src="weights.js">')]
for fn in [
    "../weights",
    "../strength",
    "../route",
    "../engine",
    "../lexicon",
    "../write",
    "refit",
    "merges",
    "graph",
    "events",
    "binding",
    "upgrade",
    "panel",
    "screen",
]:
    html += '<script src="' + fn + '.js"></script>\n'
html += "</body></html>\n"
Path("index.html").write_text(html)
if len(sys.argv) > 1:
    for fn in re.findall('<script src="(.*?)"></script>', html):
        s = Path(fn).read_text()
        assert "</script" not in s.lower()
        html = html.replace(
            '<script src="' + fn + '"></script>', "<script>\n" + s + "\n</script>"
        )
    Path(sys.argv[1]).write_text(html)
