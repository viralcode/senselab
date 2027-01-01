# SenseLab 30 · Learning reusable Python steps

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 30 builds on the [v29 Python Studio](../v29/README.md). It uses the same 910,383-parameter neural checkpoint and supports two to six explicitly separated instructions. The writer can learn a single step from a correction and use it inside a longer function. All inference, testing and lesson updates run locally.

## Try the studio

From the repository root with Python 3.12+ and Node 24+ installed, run

```sh
python3 discovery/v30/build.py
```

Open `discovery/v30/dist/SenseLab30-Studio.html` in a recent desktop browser. The first build downloads the pinned Pyodide runtime from npm unless the archive is already in `discovery/work/v29/`. The builder checks the SHA-256 digest and embeds the interpreter, licenses and neural weights in the page. The finished page works offline.

Try **Print text** or type `write a program to print hello world` and select **Run Python**. Studio handles a simple message with a literal-copy rule. It labels the result **Plain text** or **Quoted text**. This bypasses neural generation. Use quotes to preserve punctuation exactly or to print words that could describe a computation. Function test inputs stay with their request.

1. Choose **Compose steps**, then **Write Python**. Check the draft and select **Run test**. It should pass three examples, including an empty list.
2. Try **Transfer** before loading the lessons. Then select **Load two trained lessons**, **Transfer**, and **Write Python**. The new draft should multiply each number by three, keep the first three entries and sum them. Run the tests. The first result is 15.
3. For a correction of your own, choose **Custom score** and generate a draft. Edit the function to return `sum(data) + 2`. Under **Additional tests**, enter `[[[4,1,8]],15]`. Run the tests and select **Teach this correction**. Try “compute a list score from the numbers”. Use **Remove** to forget just that lesson.

Review code before running it. The local interpreter limits time, imports and output. Use it only with trusted short exercises. **Try other drafts & edits** runs generated alternatives automatically. A small test set can accept an incorrect solution.

## First-draft results

Each workflow must produce the expected type and value on all six inputs. The decoder receives only a prompt and the selected model state. These measurements exclude repair. The two optional lessons were chosen after seeing failures in the development set. They are disabled on first load.

| Task set | v29 | v30 without lessons | v30 with two corrections |
| --- | ---: | ---: | ---: |
| [Development workflows](workflows.json) | 3/96 | 61/96 | 96/96 |
| [Different combinations](transfer.json) | 8/96 | 63/96 | 96/96 |
| [Reworded development workflows](holdout.json) | 7/96 | 15/96 | 28/96 |
| [Matrix tasks, exact source match](holdout.json) | 36/36 | 36/36 | 36/36 |

The two sets of 96 sample different prompt strings from the same small vocabulary of 12 list operations and six output operations. Some programs can have equivalent behavior. The second set excludes development prompts, and neither set has been audited for overlap with v29 training. Rewordings reuse the development task semantics. The [matrix check](../v29/transfer.py) compares code to the canonical program instead of executing it. These tests measure a narrow programming skill. The v29 MBPP and HumanEval benchmarks were not rerun. Unfamiliar language is still a major limitation.

### What changed

- [Composition](compose.js) splits explicit instructions at “then”, semicolons or newlines. The original decoder generates each unary function. A deterministic joiner threads the result through simple assignments and returns. Whole-request lessons and matrix prompts retain direct decoding. A failed join falls back to the full prompt. The joiner does not prove type compatibility.
- [Local learning](writer.js) fits a projection against the fixed base model for each corrected function. Routing checks selected terms, numbers and neural similarity. The optional [training script](fit.cjs) supplies two labeled functions for tripling values and keeping the first three elements. The build embeds prompts, learned contexts and weight updates. It does not store these two answers for lookup. Each lesson adds 24,240 projection weights plus context. The underlying checkpoint was not retrained.
- [Test feedback](studio.js) checks up to five supplied examples. The [worker](py-worker.js) stops at the first failing case per draft. Repair checks the current draft first, then requests alternate neural drafts and compositions only on failure, then limited [edits](../v29/revisions.js). It stops at the first candidate passing every example. Training requires an explicit user action after the tests pass. Failed attempts do not silently update weights.
- Studio supports 16 local corrections, individual removal and undo. v30 uses its own browser storage key and leaves v29 lessons untouched. Browser storage limits can restrict persistence. The 303-token vocabulary and 108-token correction limit still apply. Composed programs can exceed the correction limit. The bracket and quote warning is a heuristic.

### Lesson checks

[Development checks](lessons.json) measured exact recall on 16 rewordings, improving from 13 to 16. On a second set, recall improved from 6/8 to 8/8. For similar requests with different requirements, teaching changed 3/16 and 2/8 outputs in v29, and 0/16 and 0/8 in v30. Unchanged answers can still be wrong. These small, author-written checks informed development.

## Reproduce

Use a disposable environment with the supplied checkpoint. The evaluation runs the generated Python subset against fixed inputs. Its restrictions are for testing local drafts and do not provide a security sandbox.

```sh
cd discovery/v30
python3 checks.py
python3 evaluate.py
python3 holdout.py
python3 build.py
```

The scripts regenerate the JSON reports. [checks.py](checks.py) also tests the 16-lesson capacity, retention of 40 earlier drafts, composition of learned steps and deferred generation of repair candidates. The original v29 build remains available. Its runtime packager now accepts an optional directory for the newer browser scripts.
