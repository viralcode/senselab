# Sense Lab | Persistent rule memory

From the repository root run `python scripts/restore.py` before working with the saved training files.

Jijo John · [jijojohn.me](https://jijojohn.me) · December 30, 2026


## What the experiment found

A network can recognize a newly taught visual transformation on different examples. Expanding memory from one to twenty labeled pairs per new family improved recognition in 44 of 50 families, tied in four and reduced accuracy in two. Most of the benefit was also available to a straightforward similarity vote on the same representation. This single run provides no persuasive evidence that differentiating through related experiences improved recognition over that control.

The score for recognizing a rule answers a different question from exact grid completion. Recognition sees an input and its transformed output and selects a family name. Completion sees two such demonstrations and a new input, then has to produce every cell of the missing output. The supplied executor uses human-written programs.

## Reuse the network

The web exercise trains on the device. Choose 1, 5 or 20 examples, then press **Recognize rule**. Compare levels on the same example. The page shows the nearest stored pair in the predicted class. Every challenge comes from a known set of 50 candidates. The teaching pairs, model features and neural scores drive the selection. The reference label is used only for grading. The exercise keeps its level and place in browser storage and retrains on reload. The separate personal notebook stores up to 300 pairs and their names on this device, in plain local storage. It learns from the saved examples when you press **Recognize**. It always picks one of the taught names. Clearing browser data removes these records.

For the full model use Python 3.12 and Node 24. Install the pinned dependencies, then run from the extracted directory.

    python -m pip install -r requirements.txt
    python online.py examples/50a16a69.json
    python online.py examples/teach-a.json --teach mirror
    python online.py examples/teach-b.json --teach "change color"
    python online.py examples/test.json

The last command retrieves “mirror” for a different pair. Use --bank path.npz for a separate notebook. The CLI stores the original input as a key, derived features, names and learned weights in personal.npz. Repeating an input replaces the old lesson. Each change rebuilds the small graph from all retained lessons with the encoder fixed. This implementation supports 3,000 distinct inputs per personal file. The personal bank is separate from the large checkpoint and from browser storage. Keep personal files private.

Input JSON contains a train array of input/output grids and an optional queries array containing grids, as in examples/. The CLI also accepts ARC test objects, ignoring supplied test outputs. Omit queries for recognition alone. For grid completion, use at most 12 teaching pairs and 12 queries as required by the original solver. A custom name can be recognized, but giving a name does not create executable code. If it names a RE-ARC verifier the CLI checks it first among the new candidates. It also checks the linked model's top five positive scores. The first program matching every demonstration can replace the previous fallback. The original exact symbolic branches still take priority. The browser exercise implements recognition, while the Python package includes the upgraded full solver. The earlier grid page retains the previous experiment's scores.

## Dataset and protocol

Michael Hodel's [RE-ARC](https://github.com/michaelhodel/re-arc) includes 400,000 procedurally generated pairs in 400 ARC training families. These are variations of 400 rules. We excluded family 40853293 due to overlapping demonstrations in the older benchmark split. We excluded any exact input grid appearing in the original development or evaluation sets, plus every repeated input within the remaining generated corpus. This is exact de-duplication, not a guarantee of unrelated semantics. We did not use ARC-AGI-2 training as a source of extra data. No evaluation answer key enters fitting or rule selection.

We sampled 50 families with seed 308 and withheld them from encoder training. From 349 other families we used up to 900 unique training inputs each, totaling **313,698**. Each of the 399 families has 90 distinct held-out pairs. New-family memory receives the first 1, 5 or 20 support pairs independently of these 90. The 50-family condition explicitly tells the classifier it is choosing among those 50. A separate mixed test evaluates competition with the original families. Remaining unused rows stay unused. results/split.json records the indices. The original ARC benchmarks had been used in previous development and are public tests, not a fresh hidden evaluation.

## Rule recognition

Each cell below counts correctly labeled pairs out of 4,500 new pairs, 90 per held-out family.

| Method | 1 lesson each | 5 lessons each | 20 lessons each |
|---|---:|---:|---:|
| Prototype on standardized features | 2,469 | 3,364 | 3,816 |
| Similarity vote with learned and raw features | 3,189 | 3,742 | 4,029 |
| Linked experience networks | 3,174 | 3,744 | 4,032 |
| Linked accuracy | 70.53% | 83.20% | 89.60% |

The 20 versus 1 lesson difference was +19.07 percentage points. A paired bootstrap resampling families 10,000 times gave a 95% interval of +13.96 to +24.76. At 20 lessons the difference from voting was +0.067 points, interval −0.111 to +0.244. These intervals condition on the chosen support, training seed and split. See results/paired.log and results/families.json.

**Mixed recognition** used a separate rehearsal bank with 20 saved examples per existing family. It was refit from scratch after adding new groups. With 1, 5 and 20 examples per new group, linked recognition on new families was 696, 2,086 and 3,293 out of 4,500. With all 399 labels competing at 20 lessons, voting got 3,314. Accuracy on the 31,410 familiar pairs fell from 23,360 correct before expansion to 22,661. There is a cost to adding classes. Before expansion there was no output for any new label, so zero correct on those labels is guaranteed and is not an informative comparison.

**Familiar recognition** with the full model on 31,410 held-out pairs yielded 30,098 correct with just the trained encoder, 29,634 with the vote, 29,597 with the linked bank and 29,973 by adding linked logits to encoder logits. For a fixed known label set, the shared classifier was strongest.

## Producing an answer

Each generated test episode consists of two demonstrations followed by a new query. Every third pair supplies the query, its output is withheld from the selector. We sum scores for the two demonstrations, try at most the indicated number of positive-scoring programs, and reject programs inconsistent with either demonstration. Abstentions count as misses. The programs are Michael Hodel’s supplied RE-ARC solvers, including for newly taught families. This is a test of routing and execution with an available rule library. Those routines were written for the same generators. High completion rates here do not demonstrate autonomous program invention.

| New-family completion, 1,500 episodes | 1 lesson | 5 lessons | 20 lessons |
|---|---:|---:|---:|
| Linked, first choice only | 1,210 | 1,362 | 1,420 |
| Vote, first choice only | 1,212 | 1,356 | 1,423 |
| Linked, up to five candidates | 1,436 | 1,487 | 1,497 |
| Vote, up to five candidates | 1,438 | 1,488 | 1,497 |

On 10,470 familiar-family episodes the encoder solved 10,392 with its first program and 10,464 with up to five. The combined version solved 10,385 and 10,463. See results/report.json for all comparisons.

| Public exact completion | Previous hybrid | Added encoder and programs | Added encoder, programs and linked memory |
|---|---:|---:|---:|
| ARC-AGI-1 | 91 / 400 | 94 / 400 | 94 / 400 |
| ARC-AGI-2 | 1 / 120 | 1 / 120 | 1 / 120 |

The three new successes were 50a16a69, c7d4e6ad and e7a25a18. All three also passed a fresh end-to-end rerun. The second benchmark's sole success is among the six IDs shared with the first. The other 114 remain unsolved. This experiment does not isolate how much the added program library alone would accomplish by exhaustive enumeration. The old solver also has a trained router and local networks. The comparison disables only the newly added linked memory. No claim of general intelligence, conversation ability, real-world perception or architectural superiority follows.

## Implementation and reproducibility

The 99,485-parameter shared classifier maps 159 engineered descriptors through two ReLU layers of 256 and 96 units to 349 outputs. The encoder trained for 20 Adam epochs. The large memory has one small net for each of 313,698 training examples. It uses a frozen 96-dimensional normalized embedding and 192 sampled anchors for coarse routing. Each example links to the top six keys in its bucket including itself, producing 1,568,490 directed peer links. An earlier training-only pass used classifier buckets. The saved and evaluated run uses sampled anchors, avoiding routing directly by the predicted label.

Each experience has its own input weights, two active hidden units on the first pass and four thereafter. A fixed projection of its key plus a bias input feeds a tanh layer. A scalar learned residual plus 2 determines its contribution to its label. The softmax loss of a retrieved group sends gradients through the weighted sum to each participating net and then into its hidden weights. Ten graph passes are used. The encoder, neighbor assignments, keys and links are frozen during this stage. The vote control uses the same keys, labels and link weights and omits the learned residuals. Small banks use exact retrieval over concatenated normalized encoder and engineered features. The two-phase approach does not jointly fine-tune the encoder with the graph.

    python verify.py
    node check.cjs
    bash retrain.sh

The first checks peer and internal derivatives by finite differences, reconstructs outputs from every stored net, checks the public scores and tests persistence, correction and all three added successes. The second runs the actual browser inference code across all 4,500 examples at three levels. The last rebuilds the new models and results in place. Run in a fresh copy. The bundled RE-ARC archive is hash checked. Source data and older solver are in ref/ and original/. The original solver's frozen outputs are reused in the public sweep. See original/README.md to rebuild those outputs. The private web deployment is separate. Floating point differences between machines can affect scores.

RE-ARC data, DSL and programs © 2024 Michael Hodel, MIT license in ref/LICENSE. See [the paper](https://arxiv.org/abs/2404.07353). ARC-AGI and ARC-AGI-2 data are distributed under Apache 2.0, see original/app/LICENSE.txt and original/README.md.
