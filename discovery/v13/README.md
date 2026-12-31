# SenseLab 13 · Learning memory

**Jijo John** · [jijojohn.me](https://jijojohn.me) · [Results and limits](RESULTS.md)

This desktop research app keeps a small trainable network for each report, combines evidence, and asks a language model to answer from the selected record. It also lets you compare new relationships using a few examples. All inference is local.

## Start

Use a desktop with Python 3.11 or 3.12. From this directory run the following command, substituting your Python executable if necessary.

~~~sh
python3.12 start.py
~~~

On Windows, use `py -3.12 start.py`. On the first run, the launcher creates a virtual environment in the parent work directory, installs dependencies, and downloads about 385 MiB of external model files plus Python packages. It verifies model files against [checksums](models.sha256). Later launches reuse the installation. The browser opens at http://127.0.0.1:8130. Keep the terminal open. Ctrl+C stops the server. Use `--base` to disable the decoder adapter, or `--db :memory:` for a disposable session.

This app requires the Python server. Opening index.html by itself will not run the language models. It binds only to IPv4 loopback. History, including older answers, lives in an unencrypted SQLite file in the parent work directory. Use example data. The server has no multi-user access controls. No account, paid API or cloud GPU is required.

## Try it

1. Choose **Fill example**, save the experience, then generate answers. Compare the actual output of the decoder alone, with up to three retrieved reports, and with a single graph-selected report.
2. Teach **Who leads Westport?** with answer **Mira**. Ask **Which station serves Orion?** with **Who leads {}?** as the next question. The program substitutes the first answer into the second question only when generation agrees with the selected record. You supplied the steps.
3. Reuse a question in History. Add a conflicting answer with the same trust from a different source. A close contest can cause the graph to abstain. Use the replace checkbox to supersede all active reports under that question. Reload and inspect History.
4. Try **Relationships** with two equally sized groups. The example names are local to this comparison. Brackets supply endpoints. The optional endpoint suggestions use [the adapted Lab 12 model](../next/README.md). Check them before comparing.

## What persists

- Each report stores an answer, source, stated trust, status, timestamp and 16 trainable parameters. A four-unit tanh network maps the source prior into an evidence strength. A shared network adds support and opposition messages. A score indicates support in this model and has no guarantee of factual correctness.
- Saving an experience updates the active local networks for that question with six regularized gradient steps. The loss backpropagates through a signed graph. It uses supplied reliability as a soft target, without a hidden truth label. Exact repeats from the same source add no support. Later answers by the same source supersede earlier ones. An explicit correction retires the entire active group. The log retains superseded records.
- Retrieval uses a 384-dimensional MiniLM embedding of each question. Only normalized identical questions share a voting group. Paraphrases can retrieve a group, but teaching a paraphrase creates a separate group. The engine treats different normalized answer strings as conflicting, even when both are valid. A similarity below 0.48 or a top-two distinct-answer gap under 0.10 stops generation for the graph. Thresholds are heuristic.
- The decoder receives a selected question and answer as text. It may still output something else. The interface shows the evidence separately, flags mismatches and never replaces the generated answer with the stored string. The default decoder has a small learned update for evidence copying.
- A separate relation experiment uses a shared projection trained with matching target-entity IDs as an imperfect signal. With multiple demonstrations per local group, temporary diagonal tanh networks adapt via pairwise gradients on the supplied examples. No relation dictionary is compiled into the predictor. The examples provide group membership, so this is supervised at demonstration time. This temporary module does not rewrite the permanent report store.

## Reproduce from a checkout

The supported CPU run used Python 3.12 and PyTorch 2.6.0. Install [requirements](requirements.txt) in a dedicated environment, then run these commands from **discovery**. Commands that train models overwrite the included checkpoints. The first two are also enough to prepare external data and models. The [parent dataset instructions](../README.md) cover FewRel provenance and the [license](../FewRel-LICENSE.txt).

~~~sh
python prepare.py
python v13/fetch.py
python v13/language.py
python v13/relations.py
python v13/beliefs.py
python v13/controls.py
python v13/adapter.py
python v13/test_memory.py
python v13/benchmark.py
python v13/benchmark.py --adapt
python v13/app.py
~~~

Use `python v13/relations.py --evaluate` to score the supplied projection once the embeddings have been computed. The browser application needs no FewRel download. The launcher's Python environment is separate from any system environment.

The two pretrained components are [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [FLAN-T5-small](https://huggingface.co/google/flan-t5-small). The repository contains the new experiment's small checkpoints, not copies of those external weights. The adapter adds rank-eight updates to query and value projections in all eight decoder cross-attention blocks. Original Transformer weights stay frozen.

## Abstention checks

The desktop graph additionally asks for a distinctive shared word on non-exact matches. After removing a short list of generic English terms, a token must occur in at most 2% of stored questions or in just one question. This heuristic was added after inspecting a missing-record test. It can reject valid paraphrases and cannot verify identity. The other comparison columns keep answering even when SenseLab declines.

~~~sh
python v13/guard_check.py
python v13/audit.py
python v13/audit.py --fresh
python v13/package_app.py SenseLab13.zip
~~~

The packaging script creates a desktop release with the three small trained checkpoints and the previous endpoint finder. It excludes local history, training rows, environments and external Transformer weights.
