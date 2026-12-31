# Sense Lab | New words, conversation memory and abstract rules

Jijo John ([jijojohn.me](https://jijojohn.me)) · December 2026


The strongest result was finding relevant dialogue turns. That improvement did not translate into reliable answers. For unlabeled audio the system split five words into dozens of groups. On abstract reasoning, most solutions came from explicit rules. This prototype does not demonstrate autonomous acquisition of arbitrary concepts, human conversation skills or general intelligence.

## What runs where

- **Sound network** runs a growing version of the earlier network.js in your browser. It starts empty. The new implementation expands each experience's output matrix whenever it sees a new label and preserves existing parameters. It uses the previous six-neighbor retrieval, local rehearsal, digit-model style belief heads and backpropagation. A second exposure to an identical feature vector activates additional hidden units. The web experiment uses a separate model from the original digit demo.
- **Discover groups** uses average-link clustering of audio features without giving it the class names or class count. This is a separate algorithm. It never receives labels through its inputs. The interface checks the largest group against the labels after grouping.
- **Fact memory** is an explicit graph with a short English grammar, stored source statements, current and previous locations, membership, exceptions and tentative induction from examples. “Mira carries Pip” and “Mira is in London” let the graph infer Pip's location. Changing Mira's location changes the current answer. A sound prediction can also recall a stored type fact with the same name. This is a string lookup between modules. Sound training does not teach the text grammar. The 900 unit checks cover nine patterns repeated with different names. They measure code behavior, not broad language competence.
- **Conversation retrieval** is a separately trained PyTorch model. A small shared neural network scores a turn using its own features and neighboring turns. Its optional reader is the existing Qwen2.5-0.5B-Instruct model. Neither language component is a part of browser inference.
- **Puzzles** adapt the growing network to cell colors and compare it with a separate symbolic search procedure. These experiments do not share trained weights.

## Results

### How much teaching does a new word require?

The five commands were up, down, left, right and stop. The test set used 2,050 clips from 230 speaker IDs in the official Speech Commands v0.02 test split. Training drew ten seeded subsets from the official training split, deduplicated by exact features, with disjoint speakers. Each larger training set extended the smaller one. The same test clips were used in each trial. Results are averages, not ten independent test sets.

| Labeled clips per word | Growing network | Weighted nearest-six vote | Nearest example |
|---:|---:|---:|---:|
| 1 | 39.60% | 39.45% | 39.45% |
| 5 | 58.35% | 58.71% | 56.92% |
| 20 | 71.98% | 72.16% | 68.76% |
| 50 | 77.42% | 77.07% | 74.09% |

The label order is fixed within a round. All query clips are forced into the five taught choices. Chance is about 20%. This is supervised classification from an empty model using fixed acoustic features. It does not test the retention of the old digits as new classes arrive. The browser uses trial one with rounded features, compact row indices and a 25-clip test subset. Row IDs seed initial weights, so browser scores can differ from the full benchmark.

For discovery, a separate digit validation set (zero to four) was used to choose a similarity threshold of 0.22 by mean adjusted Rand index. The labels of the new commands were hidden during grouping. Each trial supplied 250 examples from five balanced categories. The mean was **36.5 groups**, adjusted Rand index **0.265**, normalized mutual information **0.472**. A perfect partition would score 1 on both. The cutoff learned from digits transferred poorly. The browser's first trial yields 38 groups.

### Finding evidence and producing answers

The turn graph trained for 28 epochs on 1,028 annotated questions in the first seven LoCoMo conversations. It used only speaker and text features, position, turn links and training evidence annotations. It excluded category 5 and items lacking usable complete evidence. The last three conversations were held out. TF-IDF features are computed over each available history. The scorer sees both previous and next turns within a session. This evaluates retrospective retrieval. Image contents were omitted.

| Method | At least one supporting turn in top five | All supporting turns in top five | All supporting turns on questions needing several |
|---|---:|---:|---:|
| Word TF-IDF | 233/499 | 185/499 | 7/143 |
| Trained scorer with neighbor messages disabled at inference | 327/499 | 262/499 | 22/143 |
| Trained turn graph | 370/499 | 296/499 | 25/143 |

Some annotations list more than five supporting turns (10 of 143). Retrieving all of those is impossible with a fixed budget of five. The keyword baseline lacks the scorer's additional features, and disabling messages after training does not isolate their training benefit.

Using the same frozen local Qwen reader, I compared two retrieval methods on the same seeded 20 questions per held-out conversation. The reader received the top five retrieved turns in chronological order. With the graph, 9/60 answers exactly matched after normalization, versus 7/60 with keyword retrieval. Mean token F1 was 0.350 versus 0.306. These are custom checks, not official benchmark scores. Exact match can miss synonymous answers. Neither method returned the requested single word “unknown” on this set. This is a small pilot with only three held-out histories. Pretraining exposure is unknown.

### Generalization to unfamiliar visual tasks

The benchmark was the 400 public evaluation puzzles of ARC-AGI-1. For each puzzle a new growing network learned from up to 48 sampled demonstration cells using 3×3 local colors, a boundary code and relative coordinates. A heuristic predicts output dimensions. In a separate solver, the code searches a hand-written set of transformations, symmetries and consistent color substitutions. It accepts the first candidate with the fewest remapped colors that fits all demonstrations. The hybrid uses that rule if found and the neural output otherwise. A task counts only if a single proposed answer exactly matches every test grid. The predictors received demonstration pairs and test inputs only.

| Method | Solved |
|---|---:|
| Copy input | 0/400 |
| Growing network with local cell features | 2/400 |
| Explicit rules only | 13/400 |
| Rules with neural fallback | 15/400 |

This experiment is a public local test. No competition entry was submitted. The limited local features and hand-designed operations leave most tasks unsolved. These results cannot measure general intelligence by themselves.

## Run it locally

Extract the archive and run from its root. The browser lab has no dependency on an external inference service. Run the following and open http://127.0.0.1:8080/web/ in a browser.

    python -m http.server 8080 --bind 127.0.0.1

Run the JavaScript checks using Node 24. The browser stores lesson features and text locally and reconstructs the sound network by replaying lessons. Avoid sensitive data on a shared device. The recording picker depends on the browser's codec support. No user recordings were used in these benchmarks.

    node facts-test.cjs
    node audio-check.cjs

For research replication use a fresh copy on Linux with Python 3.12, Node 24, curl and a CPU build of PyTorch 2.8. The exact run used torch 2.8.0+cpu. Results may vary across hardware and library versions.

    python -m pip install -r dependencies.txt
    python retrieval-check.py
    python talk.py

The packaged turngraph.pt allows retrieval without downloading the corpus. Enter statements as separate lines and end questions with a question mark. /undo removes the last statement and /exit quits. This session is in memory only. A short question retrieves up to five candidate statements. To also get a generated answer, use the optional reader. It can hallucinate. Keep the evidence visible.

    python downloads.py --reader
    python talk.py --read

To reproduce the dialogue experiments, the downloads script verifies the LoCoMo and model files against downloads.sha256. The reader option requires about 1 GB of downloads. Run in this order. For retrieval alone omit --reader and answer.py.

    python downloads.py --reader
    python memory.py
    python answer.py
    python retrieval-check.py

The acoustic benchmark downloads the 2.43 GB Speech Commands archive. The script uses build inputs from the supplied code. The network implementation is generated from network.js with build_js.py and is also supplied in growing.js. The puzzle script downloads the public ARC repository and checks its digest. The exact archive corresponds to commit 399030444e0ab0cc8b4e199870fb20b863846f34.

    bash run-speech.sh
    python puzzles.py

Use acoustic-summary.json for means, standard deviations, minima and maxima, in that order. speech.json and trials.json contain the per-trial groups, counts and selected indices. retrieval.json holds evidence and ranked turn indices, and reading.json records question-level metrics. puzzles.json records per-task rule names and outcomes. The scripts write local outputs when rerun. Use a fresh directory to preserve the original run.

## Research and data

Recent research shaped the tests. These implementations are small original experiments, not reproductions of the papers.

- [Virtual Category-Guided Continual Generalized Category Discovery](https://arxiv.org/abs/2607.04984), 2026, motivated testing category discovery separately from learning supplied names. That work concerns vision. This experiment uses sound.
- [JustMem](https://arxiv.org/abs/2609.19877), 2026, motivated evaluating the sufficiency of retrieved evidence. The next experiment should vary the five-turn limit adaptively.
- [APEX-MEM](https://arxiv.org/abs/2604.14362), 2026, and [LongMemEval](https://arxiv.org/abs/2410.10813) motivated explicit storage of earlier states, corrections and unknowns.
- [LoCoMo](https://arxiv.org/abs/2402.17753), Maharana et al., ACL 2024. [Data repository](https://github.com/snap-research/locomo). The conversations are constructed with machine and human input. They are not private user chats.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), pretrained reader. Downloaded separately. Weights unchanged.
- [Speech Commands](https://arxiv.org/abs/1804.03209), Pete Warden, v0.02, CC BY 4.0. The browser files contain 25 renamed unmodified WAV clips and extracted acoustic vectors for 250 other recordings. web/examples.json lists the original filenames. The license is in web/LICENSE.txt.
- [ARC-AGI-1](https://arcprize.org/arc-agi/1) and [public data](https://github.com/fchollet/ARC-AGI), François Chollet. The newer [interactive ARC-AGI-3](https://docs.arcprize.org/get-started/arc-agi-3-overview) involves a different kind of generalization and was not evaluated here.
