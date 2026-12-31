# SenseLab 21 · Offline Python writer

**Jijo John** · [jijojohn.me](https://jijojohn.me)

Open `SenseLab21.html` in a recent browser, wait for **Local models ready** and enter a short request in English. There is no cloud inference, external model download or API key. The browser displays Python and checks syntax locally. It never executes the generated code.

Try **create a while loop**. With no bounds specified the trained model uses a small example.

```python
i = 1
while i <= 5:
    print(i)
    i += 1
```

Change the instructions to “Count down from 12 to 1 using a while loop” or “Keep even numbers then square them then sum them”. Expand **How SenseLab wrote this** to inspect the actual token predictions. Review all code before running it, especially loops, file access and network requests. Some application examples require third-party packages.

## How it works

A [learned router](router.py) picks one of six subject areas. Each writer encodes prompt features in four groups that exchange information through learned gates. Gradients pass through the connected groups during [next-token training](train.py). Each writer trains separately. The six writers do not update each other, learn from browser prompts or share a joint loss with the router.

The [decoder](decoder.js) uses the encoded context, recent code tokens and, in some writers, token or line position. It predicts lexical tokens until an end symbol or a length limit. Some predicted tokens copy an integer from the request. Ordered word features help preserve the sequence of transformations. Low certainty can trigger another decode from a shorter prompt. A file-read check can trigger a retry or block a conflicting write. These heuristics can miss errors.

The [build](build.py) embeds weights, vocabularies, inference code and a syntax parser. It excludes training programs and test answers. The buttons submit ordinary prompts. Familiar sequences may be memorized. This is a small Python-only experiment with limited vocabulary and context. It can produce valid Python for the wrong problem, repeat an example, omit a constraint or invent an import. Do not rely on it for unrestricted programming, other languages, long conversations or large applications.

## Training

| Writer | Prompt/code pairs | Target programs per writer | Parameters | Epochs this release |
| --- | ---: | ---: | ---: | ---: |
| [Loops](data.py) | 12,792 | 246 | 117,545 | 17 |
| [Ordered transformations](chains.py) | 24,908 | 958 | 119,226 | 13 |
| [Python essentials](everyday.py) | 4,344 | 181 | 889,258 | 35 |
| [Applications](practical.py) | 1,512 | 42 | 200,371 | 32 |
| [Algorithms](algorithms.py) | 3,192 | 228 | 891,590 | 32 |
| [Arrays](array_corpus.py) | 15,936 | 249 | 267,766 | Reused from v20 |

Five new writers trained on 46,748 pairs. The combined 62,684 pairs include synthetic variants, repeats and many prompts per target. Program counts are local to each writer. The router trained for nine epochs on 52,767 overlapping labeled examples. Its 243,102 parameters bring the total to 2,728,858. Each new writer's JSON records training history. Token errors there are measured with the correct preceding tokens supplied.

## What worked and what failed

[All 60 browser requests and outputs](report.json) · [Verification code](verify.py)

Offline Chromium produced 56 exact reference matches and 58 nonempty outputs that compiled with Python 3.12. A first run had 55 matches. A file-read retry was added after observing a CSV read request produce a writer. That example is now a regression test. The suite includes familiar examples and selected rewordings. It measures development progress and cannot estimate accuracy on arbitrary coding questions.

The verification script executed 40 selected, reference-matching outputs in Python. All 245 input checks passed, including 192 inputs across six transformation programs. The remaining outputs received no behavioral test. The twelve combinations withheld from their respective training generators (six loops and six multi-step transformations) all matched and passed their execution checks. The components and wording patterns are familiar. These tests give limited evidence of recombination within that grammar.

Four failures remain in the report. A breadth-first traversal request produced depth-first traversal, a decorator request produced an array operation, triangle area yielded no displayed code, and a pangram prompt produced an invalid draft. Even a successful parse cannot establish correctness.

## Build from the included checkpoints

Use Python 3.12 and Node.js 24. The following commands start in `discovery/v21`. Only installation requires network access. The resulting HTML runs offline.

```sh
python -m pip install numpy==2.3.5 playwright
npm ci --ignore-scripts
python build.py ../dist
python -m playwright install chromium
python verify.py ../dist/SenseLab21.html
python build.py ../dist
```

The last command includes the updated report in the ZIP. Set the CHROMIUM environment variable to use an existing Chromium executable. Run verification only with trusted, reviewed local test sources. The script compiles drafts and executes selected exact matches against local reference programs.

## Retrain

Use a working copy. These commands overwrite the five new checkpoints and the router. The release used CPU PyTorch 2.6.0. Results can vary with numerical libraries or hardware.

```sh
python -m pip install torch==2.6.0
python train.py loops
python train.py general
python practical.py
python algorithms.py
python chains.py
python router.py
python build.py ../dist
python verify.py ../dist/SenseLab21.html
```

The array weights are already included. To reproduce their conversion in a full repository checkout, run `python import_arrays.py ../v20/writer.json`. The [v20 directory](https://github.com/viralcode/senselab/tree/main/discovery/v20) contains that model's original training script. To broaden the training set, add aliases and reviewed programs to [examples.txt](examples.txt) or [practical.txt](practical.txt), retrain the corresponding writer and router, rebuild and test new prompts separately.

## Sources

* [programs.json](programs.json) records 16 prior SenseLab examples, 60 adapted [30 seconds of code](https://github.com/30-seconds/30-seconds-of-python) examples under [CC BY 4.0](CC-BY-4.0.txt) and nine [Keon](https://github.com/keon/algorithms) examples under the [MIT license](Keon-MIT.txt). Individual links are in the data.
* [algorithms.json](algorithms.json) contains adapted excerpts from [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python/tree/9059f70e80e3be3c987b9e7c20d63f5053b0d440) under its [MIT license](TheAlgorithms-MIT.txt). Excerpts may lack context or dependencies. Adaptations include formatting, selection and changes in behavior. The optional `python algorithms.py fetch` rebuilds the selected entries from the pinned archive.
* The browser bundles the Lezer Python parser. Dependency versions are pinned in [package-lock.json](package-lock.json). The HTML includes software and training-source notices. Preserve relevant attributions when reusing generated excerpts.
