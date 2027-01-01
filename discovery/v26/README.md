# SenseLab 26 · Composing Python workflows

**Jijo John** · [jijojohn.me](https://jijojohn.me)

The v25 research writer passed 0 of 16 five-step tasks. Thirteen drafts never finished, two had syntax errors and one failed at runtime. The v26 system passed all 16 with the same inputs and tests. It changes both the training objective and the way the prompt is decoded.

## Try it offline

Open **SenseLab26.html** in desktop Chrome. Press **Write Python**, check that the heading says **Workflow Transformer · 25M**, then press **Run example**. The initial example takes the numbers above 11, multiplies each by 3 and sums the first two. For `[5,12,15,40]` it returns 81. Change 11 to 13, enter `[[5,12,15,40]]` under Arguments, and test for 165. The outer array holds the function arguments.

The workflow writer runs locally in a worker. The initial load and token generation can take several seconds. Choose **Workflow 25M** to use only this writer. Automatic mode tries it first for four or more steps and may fall back to earlier neural models. Check the heading to see which model produced a draft. The examples contain prompt text, arguments and expected values. Only the prompt and network weights go to the workflow worker.

Use 2 to 16 short steps separated by “then”. Start with an input operation such as “copy the numbers”, “sum each row” or “trim each word”. Finish with a result such as “return the list”, “sum the results” or “join with spaces”. Try these prompts.

- Copy the numbers then add 19 to each then keep numbers above 19 then sum the results
- Trim each word then keep strings containing e then uppercase the strings then sort ascending then join with spaces
- Split the text into lines then remove strings starting with n then remove all occurrences of a then reverse the order then return the list

## How the model writes code

The 25,128,574-parameter connected Transformer starts from the [v25 research writer](../v25/README.md). The first four layers stay fixed. The last two layers, final normalization and output projection expose 8,625,194 trainable parameters. Within a layer, related experts exchange differentiable signals. This release tests generation behavior and makes no claim that the expert connections explain the gain.

Training aligns short instructions with Python spans drawn from the v25 generator. This gives the model an explicit boundary for each operation. The original run uses 66 distinct normalized pairs. A second pass adds 84 alternative wordings. A full-batch pass rehearses all 150 pairs. The final readout is trained against rounded weights on the same 2,299 training targets. This corrected a quantization error where the exported checkpoint used `split()` for a line split.

At prediction time a deterministic parser separates clauses and replaces a single signed integer or single character in each with a copy slot. Each clause receives a fresh attention cache. The network predicts tokens including the function definition, variable bindings, indentation and return. The decoder restores literals and joins the predicted spans without writing additional Python. The fixed variable convention connects the steps. Low-confidence, incomplete or malformed drafts can be rejected. No dictionary of Python bodies is consulted, and the model never receives the reference solution or unit tests. The CLI checks Python structure with the AST. The browser checks the layout and compiles with MicroPython. They may reject different malformed drafts.

## Evaluation and limitations

| Evaluation | Passed | How to interpret it |
| --- | ---: | --- |
| Original v25 failures | 16/16 | Regression set inspected during development |
| New workflow combinations | 128/128 | Unseen combinations of familiar operations and phrasing |
| Independent variations | 24/24 | Reordered or repeated steps, new constants and characters |
| Reworded independent variations | 6/24 | 18 abstentions. Wording remains fragile |

The [full report](results.json) includes prompts, generated code, execution verdicts and a digest of the exported weights. The first two sets use the unchanged v25 generator and six execution checks per prompt. All 144 programs also matched the reference source exactly. The 128 IDs were sampled with seed 26002 from 6,200,000 through 9,899,999, outside the v25 training range. For efficiency the evaluator batches unique normalized clauses within each set. Browser and CLI inference decode the requested clauses directly.

The independent set uses ten checks per prompt and separate expected-value calculations in [benchmark26.py](benchmark26.py). Its 24 prompts cover four patterns with six parameter choices each. The reworded set uses the same behaviors. The failures influenced the additional training phrases, so the wording scores are development results. No complete evaluation prompt appears in the fine-tuning pairs. Individual operations and target spans are intentionally familiar. All four sets were reused to check regressions.

| Training stage | Original | New combinations | Independent | Reworded |
| --- | ---: | ---: | ---: | ---: |
| Short spans | 16 | 128 | 24 | 0 |
| Added wording | 14 | 118 | 24 | 6 |
| Joint rehearsal | 15 | 128 | 24 | 6 |
| Calibrated export | 16 | 128 | 24 | 6 |

These results establish composition under a limited instruction grammar. They provide no evidence of general algorithm invention. The model can memorize a span, miss a negation or type change, and generate plausible but incorrect code. It lacks a cross-step type checker. Test edge cases before use. The v25 broader MBPP score has not been remeasured for this release.

## Reproduce

Keep discovery/v21 through discovery/v26 together. The source archive includes all six folders. Use Python 3.12 and a disposable Linux environment with libseccomp for the execution tests. The v22 judge uses a restricted subprocess with resource limits. Never run untrusted code in a sensitive environment. Training and inference require PyTorch and NumPy. The inherited judge also imports Playwright.

```sh
cd discovery/v26
python -m pip install numpy==2.3.5 torch==2.6.0 playwright==1.62.0 scikit-learn==1.8.0
python writer26.py 'copy the numbers then add 19 to each then keep numbers above 19 then sum the results'
python -m unittest -v
python benchmark26.py --out runs-report.json
```

To retrain from the previous checkpoint, run the following in the same directory. The published CPU run completed 82, 100, 20 and 19 optimizer steps respectively. The first and third commands permit early stopping. Floating point variations can change training results. The last command evaluates the new export without overwriting the published report.

```sh
python tune.py runs/first
python tune.py runs/expanded --base runs/first --epochs 100
python tune.py runs/polished --base runs/expanded --polish --epochs 20
python calibrate.py runs/polished runs/final
python benchmark26.py --weights runs/final --out runs/final-results.json
```

To build the demo with Node.js and npm, the builder uses workflow.json and workflow.npz from this directory. It also includes the [v25 compact policy](../v25/learning.json) and earlier writers. Use a working copy if substituting new exports. Update results.json with the corresponding evaluation before checking parity.

```sh
cd ../v22
npm ci --ignore-scripts
cd ../v26
python build.py ../dist
python -m playwright install chromium
python browser_test.py ../dist/SenseLab26.html
```

The browser test runs the examples and compares the original 16 outputs byte for byte with the Python report. Set CHROMIUM to a local Chromium executable if needed. See [data provenance](../v25/DATA.md) and the license notices in the page and source package.
