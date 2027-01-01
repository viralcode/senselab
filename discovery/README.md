# Relation explorer

**Jijo John** · [jijojohn.me](https://jijojohn.me) · Sense Lab 11

> [SenseLab 30 · Composing Python steps and learning corrections](v30/README.md) · [Transfer results](v30/transfer.json) · [Wording and matrix tests](v30/holdout.json)

> [SenseLab 29 · Python studio and local corrections](v29/README.md) · [Results](v29/results.json)

> [SenseLab 28 · Python generation and learning from tests](v28/README.md) · [Execution results](v28/exact.json)

> [SenseLab 27 · Learning English paraphrases](v27/README.md) · [New wording test](v27/blind.json)

> [SenseLab 26 · Composing Python workflows](v26/README.md) · [Execution results](v26/results.json)

> [SenseLab 25 · Training, growing experts and execution feedback](v25/README.md) · [Results](v25/results.json)

> [SenseLab 24 · Connected Transformers and controlled comparisons](v24/README.md) · [Results](v24/results.json)

> [SenseLab 23 · Neural code review and offline tests](v23/README.md) · [MBPP results](v23/benchmark.json)

> [SenseLab 22 · Write and test Python offline](v22/README.md) · [MBPP comparison](v22/benchmark.json) · [Learning from examples](v22/arithmetic.json)

> [SenseLab 21 · Broader offline Python training](v21/README.md) · [Evaluation](v21/report.json)

> [SenseLab 20 · Python generation from prompts](v20/README.md) · [All test outputs](v20/results.json)

> [SenseLab 19 · Discover a rule from examples](v19/README.md) · [Evaluation and limitations](v19/RESULTS.md)

> [SenseLab 18 · Math and Python](v18/README.md) · [Training and test results](v18/RESULTS.md)

> [SenseLab 17 · Expanded training and offline question answering](v17/README.md) · [Results and controls](v17/RESULTS.md)

> [SenseLab 16.1 · Multimodal reading room](v16/README.md) · [Evaluation](v16/RESULTS.md)

> [SenseLab 15 · Learning by experiment](v15/README.md) · [Results](v15/RESULTS.md) · [Browser lab](v15/SenseLab15.html)

> [SenseLab 14 · Unlabeled relationship discovery](v14/README.md)

> [SenseLab 13 · Learning memory and language generation](v13/README.md) · [Evaluation](v13/RESULTS.md)

> [SenseLab 12 · Joint entity finder and evidence controls](next/README.md) · [Evaluation](next/RESULTS.md)

Which sentences express similar relationships when there is no list of possible categories? This experiment learns a similarity function and groups observations. It can propose links between new expressions. Group titles come from the input. They do not define verified meanings.

[Results and failure analysis](RESULTS.md) · [Interactive source](index.html) · [Training log](train.log) · [Invented word controls](novel.json)

## Try it

Open index.html in a downloaded checkout, keeping its sibling scripts in place. From this directory, `python build.py Relations.html` makes a portable HTML file. Open it in a browser with JavaScript enabled. No remote model calls are made. The saved input option uses browser local storage.

1. Select **Invented words**. Two different expressions, “daxes” and “velps”, occur with the same two ordered pairs. Inspect one of the rows to see the evidence and cosine similarity before and after local training.
2. Select **Remove evidence**. One repeated pair changes. Without enough supporting pairs, the two expressions split. You can also turn off local training under **Model and evidence**.
3. Paste your own English sentences, one per line. Correct entity selections using two brackets, for example `[Anika] maintains [North Pier].` The first bracketed name is the first endpoint. The automatic finder can reverse roles, invent a pair or miss important words.

For command-line use, Node.js 24 requires no additional packages.

~~~sh
printf '%s\n' '[Ada] founded [Westwind].' '[Noor] founded [Oak].' '[Mira] works at [Westwind].' '[Tom] works at [Oak].' | node run.cjs
node novel.cjs
~~~

The CLI uses the connected encoder by default. Add `--hybrid` for equal parts neural and word similarity or `--no-pairs` to disable temporary fitting.

## What is learned

**Data.** The public [FewRel repository](https://github.com/thunlp/FewRel) supplies Wikipedia examples from Han et al., [FewRel](https://aclanthology.org/D18-1514/) (2018). The [upstream license notice](FewRel-LICENSE.txt) is included. [prepare.py](prepare.py) downloads train_wiki.json and val_wiki.json and verifies exact SHA-256 hashes. It shuffles the rows, masks both entities and strips category identifiers before training. Pair direction and the target entity ID come from annotations. A separate file holds validation labels, opened by the scorer after grouping. This is weak supervision. The experiment does not mine arbitrary unannotated documents from scratch.

**Encoder.** On 44,800 training rows, sample two partial views of each context. For approximately three quarters of eligible cases, replace the second view with another context ending at the same target entity. A shared target is an imperfect clue to a common relationship. [train.py](train.py) optimizes symmetric contrastive cross-entropy over 448 pairs at temperature 0.085. Rows sharing the target are excluded as negatives. Training uses six passes, AdamW, 23% feature dropout and the seeds recorded in code. No relation names, classification targets or number of groups enter the loss.

Each example instantiates a network with shared parameters. The encoder pools up to 64 weighted hashed context features into 80 dimensions. A learned gate mixes each activation with up to five nearby contexts using squared lexical overlap. Both source and neighbor activations receive gradients through the shared model. A second model trains without messages. The final encoding is projected and normalized. [features.js](features.js) and [runtime.js](runtime.js) implement the browser path.

**Automatic mentions.** [mention.py](mention.py) trains a separate convolutional network on the first marked spans in the same training sentences. Its five token labels identify background and the beginning or continuation of each endpoint. These are supervised entity boundaries and roles. [select.js](select.js) chooses two non-overlapping spans of at most ten tokens. A user can override this selection. The validation experiment uses FewRel tokenization. The editor tokenizes pasted text locally.

**Discovery.** The group count is free. Each observation links to up to 15 nearest neighbors. Edges above cosine 0.20 receive weight equal to the square of the excess. [group.js](group.js) uses deterministic multilevel modularity optimization. The graph is rebuilt for each collection and can change with input order. A group can span more than one relation or split a single relation. The experiments operate on the entire evaluation pool without its labels.

**Online learning.** The optional editor step instantiates a separate diagonal tanh layer with 80 scales and 80 biases for each expression between two mentions, including their order. Expressions with at least two distinct shared ordered pairs form a training edge. This threshold is a design decision. For 24 gradient steps, both endpoints move toward the other's mean output, with a penalty on changes from the identity parameters. No one assigns an alias label. New uses of the same expression share its transformation. Weights are rebuilt when the text changes. The original encoder is frozen. This step is tested separately on invented words. It is disabled for the FewRel scores, since that experiment assesses the corpus encoder.

## Reproduce

Use Python 3.12, Node.js 24, a Unix shell, CPU PyTorch and several GB of available RAM. From this directory in a fresh clone run

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
bash run.sh
~~~

Retraining overwrites outputs. All tensor and corpus intermediates live in work/. The fitted connected and isolated encoders are stored as NumPy files. The browser uses full-precision encoder.js and finder.js. The raw FewRel files are downloaded on demand. [test.cjs](test.cjs) compares PyTorch and JavaScript activations after the intermediate files have been built. [assignments.npz](assignments.npz) stores group ID, nearest row and nearest row after the phrase exclusion, in shuffled validation order for each method.
