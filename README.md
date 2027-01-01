# SenseLab

**Jijo John** · [jijojohn.me](https://jijojohn.me) · Research code and experimental results

[Read the 14-page paper](paper/AgreementUpdates.pdf) · [LaTeX source](paper/main.tex) · [Datasets and attribution](DATASETS.md) · [Replication protocol](replication/README.md)

## Offline chat and Python generation

[SenseLab 30](discovery/v30/README.md) now includes **Chat** alongside **Python studio**. It runs offline with SenseLab’s own weights. The non-Transformer writer has **1,156,576 parameters**. A recurrent dialogue decoder, prompt classifier and short-passage reader bring the combined total to **1,803,892** before local lessons.

In **Chat**, try “How does a neural network learn?” followed by “Give me an example”. Paste short notes and ask about them, or send a Python request and open the draft in Studio. Starting a new chat or reloading clears conversation memory.

The model learned a limited set of subjects. In [additional checks](discovery/v30/chat_report.json) it matched the topic on 18/20 new phrasings and extracted the exact answer for 10/12 questions on short notes. These tests leave open-ended conversation quality unmeasured. See [training, examples and limitations](discovery/v30/RESEARCH.md#conversation-and-reading).

**Python studio** can generate short functions, connect up to 24 explicit steps, infer list and text pipelines from examples, and ask for a distinguishing input when several programs fit. The browser can retain tested solutions and reuse their parts. Everything runs locally in the built page.

From the repository root, run `python3 discovery/v30/build.py` with Node installed. Open `discovery/v30/dist/SenseLab30-Studio.html`. Choose **Learn a function from examples**, **List pipeline** and **Generate and check function**. Save the solution, then ask for `Sort distinct magnitudes then sum the list`. See the [walkthrough and test instructions](discovery/v30/README.md#try-the-studio).

For a rank request, try **Distinct rank** followed by **Write Python** and **Run test**. The [rank update](discovery/v30/RESEARCH.md#rank-selection) adds 6,536 parameters to the existing byte decoder. It generates a one-pass function for the second largest distinct value without sorting. On 28 [rank development checks](discovery/v30/selection_report.json) with 57 inputs each, the previous byte model passed one and the updated model passed all 28. This is a focused test of one algorithm family.

### What the tests show

| First drafts without saved lessons | Previous v30 | Current v30 |
| --- | ---: | ---: |
| [New descriptions of familiar functions](discovery/v30/learning_report.json) | 3/20 | 16/20 |
| [Earlier unfamiliar wording](discovery/v30/reasoning.json) | 37/96 | 75/96 |
| [Additional unfamiliar workflows](discovery/v30/learning_report.json) | 12/96 | 22/96 |
| [MBPP development subset](discovery/v30/public_report.json) | 43/401 | 45/401 |
| [MBPP additional subset](discovery/v30/public_report.json) | 36/369 | 41/369 |

The internal sets and first MBPP subset informed routing. The adapted [public check](discovery/v30/RESEARCH.md#public-problems) accepts only compatible JSON examples. Most public problems still fail. **General programming intelligence and an overall gain per parameter remain unproven.**

The [data experiment](discovery/v30/efficiency_report.json) varied the number of descriptions for 35 task targets over three seeds. The [compressed extension](discovery/v30/capacity_report.json) retained the larger variant's internal scores with 48.5% fewer added parameters. In a separate [program search experiment](discovery/v30/discovery_report.json), 16/16 designed tasks passed four additional inputs after learning from three examples. Reusing their solutions reduced search expansions from 62,612 to 432 on six related tasks. Both search conditions passed 6/6. See [methods and limitations](discovery/v30/RESEARCH.md).

### Earlier v29 benchmarks

These results apply to v29. Its Linux protocols differ from the v30 JSON subset evaluator. HumanEval has not been rerun for v30.

| Writer and task | Result | What was measured |
| --- | ---: | --- |
| [v29 · MBPP](discovery/v29/results.json) | 61/500 | First drafts from descriptions alone. All 61 passing programs matched training outputs. |
| [v29 · MBPP with one visible test](discovery/v29/README.md#execution-results) | 80/500 | The system used an example to check alternative drafts and edits. Six passes differed structurally from all training programs. |
| [v29 · Withheld matrix combinations](discovery/v29/results.json) | 36/36 | First drafts on a narrow family of matrix operations. |
| [v29 · Local corrections](discovery/v29/learning.json) | 8/8 original, 6/8 reworded | Exact reproduction of user-supplied corrections in a development check. |

The v29 [control without peer messages](discovery/v29/control.json) passed 62/500 MBPP tasks on its first attempt. The single training run gives no evidence that communication between groups improved this score. Most open-ended programming requests remain beyond the writer's scope.

### Earlier Python experiments

- [v28](discovery/v28/README.md) explores generation and learning from examples with a local Python interpreter.
- [v27](discovery/v27/README.md) adds an English encoder to the workflow writer. It solved 13 of 16 newly worded tasks.
- [v26](discovery/v26/README.md) uses a separate 25.1-million-parameter Transformer to compose list and text workflows. It passed [16/16 original tasks, 128/128 new combinations and 24/24 independent variations](discovery/v26/results.json). Rewording those variations lowered the score to 6/24.

These studies use different models and test sets. The workflow scores measure composition of familiar operations and cannot be compared directly with MBPP.

## Research background

Can small networks attached to individual experiences learn from related experiences? What happens if we also push them to agree?

The paper starts with a counterexample. Two modules give opposite errors that cancel exactly. An update that reduces their disagreement can still move the correct prediction off target. The main experiments trace the gradients responsible for this effect. Three appendices ask a separate question about learning through shared supervision on grids, speech and text.

[Passage continuation across 22 religious works and collections](readings/) · [Offline demo](readings/index.html) · [Evaluation by work](readings/report.txt)

[Generate text word by word](generate/) · [Next-word evaluation](generate/RESULTS.md) · [Browser files](generate/index.html)

[Story memory](story/next/) · [Ownership and writing results](story/next/RESULTS.md)

[Story writer](story/) · [Transformer and connected memories](story/README.md) · [Evaluation and sample stories](story/RESULTS.md)

[Relation explorer](discovery/) · [Category-free grouping results and limitations](discovery/RESULTS.md)

## Start here

Use Python 3.12, Node.js 24 and a Unix shell. The browser demos need only Python to serve the files and a modern browser. Run commands from the repository root. Allow about 3 GB for the checkout, history and restored arrays, plus additional space for optional training data.

~~~sh
git clone https://github.com/viralcode/senselab.git
cd senselab
python3 -m http.server 8080 --bind 127.0.0.1
~~~

Open [the experiment menu](http://127.0.0.1:8080/). For relation discovery, select **Relation explorer** and try **Invented words**. For short fiction, select **Story writer**, enter an English opening and click **Continue story**. For the earlier language model, select **Word by word**, type your own opening and click **Generate**. To explore retrieval, try **Between the verses**, choose **Peter’s promise** and switch between the linked model and BM25. The neural model ranks preselected candidates in your browser. The reference list grades the result after inference. The menu also covers rule memory, abstract puzzles, new words, sound and vision, and spoken digits.

For a compact illustration of peer gradients, open [the first interactive graph](early/ExperienceLab/ExperienceGraph.html) locally and select **Simulate one training step**. The [example CLI](early/ExperienceLab/CLI.md) has no npm dependencies.

## Check the results

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r replication/requirements.txt -r image_experiments/requirements.txt
python scripts/restore.py
bash scripts/check.sh
~~~

The restoration script joins and verifies the image, grid and speech checkpoints and the RE-ARC archive without downloading anything. The check script runs the synthetic sample, tests the saved grid networks, replays browser models, audits speech predictions and runs the early graph and fact tests. Run Python with assertions enabled. For the full synthetic comparison and numerical derivative checks use the following commands.

~~~sh
(cd replication && python verify_run.py --full --jobs 4)
(cd bible && python search.py Luke.15.22)
(cd memory && python online.py examples/50a16a69.json)
(cd speech && python predict.py web/model/0.wav)
~~~

To build the paper install TeX Live with the LaTeX extras and Latin Modern fonts. Run `bash paper/build.sh`. The entry point is `paper/main.tex` and it includes `paper/followup.tex`. The PDF is a research manuscript. There is no claim of peer review or arXiv acceptance.

## What the experiments show

| Question | Observation | Where to check |
|---|---|---|
| Can agreement hurt the average? | On synthetic rotations, average member squared error dropped from 0.833 to 0.201 while ensemble squared error rose from 0.004 to 0.171. The sign can change with supervision and strength. | [Sections 1–8](replication/README.md) |
| Does reducing disagreement change decisions? | A strong update changed 15 of 10,000 digit decisions and 31 of 10,000 clothing decisions. | [Sections 9–10](image_experiments/README.md) |
| Can a few examples teach a new rule? | With 20 examples per new family the linked bank identified 4,032 of 4,500 transformations. Voting got 4,029. Recognition sees both grids. | [Appendix A](memory/README.md) |
| Can it fill in a new grid? | The augmented solver completed 94/400 ARC-AGI-1 and 1/120 ARC-AGI-2 tasks. The encoder and hand-written program library reached both scores without linked memory. | [Appendix B](memory/results/report.json) |
| Can it recognize spoken digits? | Linked memories without class heads got 3,676/4,107. A vote got 3,677 and a Transformer got 3,736. | [Speech study](speech/README.md) |
| Can it retrieve links from an unseen book? | For 1,091 Luke verses with positive references, top-five hits were 617 linked, 610 isolated and 590 BM25. The linked advantage over isolated networks was uncertain. | [Appendix C](bible/README.md) |

The models use different inputs, supervision and weights. The experiments establish neither human-like reasoning nor consistent superiority of peer learning. The additional studies are exploratory. Some comparisons and examples were selected after inspecting results.

## Reproduce or extend a study

Use a fresh checkout for each full retraining run because scripts regenerate outputs. The root environment above is enough for the core audits. Use each study’s own dependency file in a separate environment when training larger models.

| Folder | Contents and starting points |
|---|---|
| [replication](replication/) | Simulation, gradients, synthetic worlds, ablations, individual supervision and strength sweeps. |
| [image_experiments](image_experiments/) | PCA, MNIST and Fashion-MNIST classifiers, peer weights and an audiovisual pilot. Run `python scripts/datasets.py mnist` from the root before the local protocol. |
| [linklab](linklab/) and [live](live/) | Weakly supervised sound and handwriting experiments, feature caches and live demos. |
| [speech](speech/) | Large digit experiment, class heads, claim verification and attention controls. Use `bash run.sh` in that folder for retraining. |
| [concepts](concepts/) | New-word learning, unsupervised grouping, conversation retrieval and a small explicit fact store. See [dependencies](concepts/dependencies.txt). |
| [memory](memory/) | Persistent rule learning, trained banks, program selection and [the earlier puzzle solver](memory/original/). Run `bash retrain.sh` from memory on Linux. |
| [story](story/) | TinyStories Transformer with a connected topic planner, offline browser, learned weights, evaluations and training scripts. |
| [generate](generate/) | Word-level language model with learned passage networks, browser UI, CLI, controls and checkpoints. |
| [readings](readings/) | Continuation retrieval across 22 collections. Run `python restore.py` from readings to restore the separate 72,296-memory model and corpus. |
| [bible](bible/) | Text data, rankers, evaluation by chapter, example search and a browser implementation. Use `bash reproduce.sh` from bible on Linux. |
| [early](early/) | Historical prototypes, the earlier manuscript and its own replication code. Consult the main paper above for current findings. |

## Third-party materials

Third-party data, models and programs retain their respective terms. See [DATASETS.md](DATASETS.md). The author has not selected a general reuse license for the original project code or manuscript.
