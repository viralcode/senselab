# Sense Lab | Learning spatial rules

Jijo John ([jijojohn.me](https://jijojohn.me)) · December 2026


## What changed

The original combined solver solved 15 of 400 public ARC-AGI-1 evaluation puzzles. The new combined solver solved 91, retaining all 15 and adding 76. That raises exact accuracy from 3.75% to 22.75%. The new experience network by itself went from two to 19 when given selected spatial attributes. A weighted vote on the same representations solved exactly the same 19 tasks. These results support adding spatial structure and explicit rule search. They do not establish an advantage from backpropagation between experiences.

The harder test is generalization. The only success on the second benchmark used geometric rules and shared an ID with the first benchmark. No method here solved a task in the remaining 114. The solver still struggles when a new task requires an operation outside its library or a sequence of interdependent decisions.

## Exact results

One proposed answer per task. A task passes only if every output grid has the reference dimensions and every cell matches. Each configuration was scored independently. Diagnostic variants are supplied for comparison. We did not choose the highest-scoring variant after grading.

| Solver | ARC-AGI-1, 400 tasks | ARC-AGI-2, 120 tasks |
|---|---:|---:|
| Original local experience network | 2 | 0 |
| Original rules + local network | 15 | 0 |
| Spatial features + nearest neighbor | 18 | 0 |
| Spatial features + weighted vote | 19 | 0 |
| Spatial features + trained experience network | 19 | 0 |
| All explicit rules in priority order | 71 | 1 |
| Rules, then relational trees | 89 | 1 |
| Rules, then spatial network | 84 | 1 |
| Rules, then fixed selection between trees and spatial network | 92 | 1 |
| Rules and trees with a weighted vote replacing both neural components | 92 | 1 |
| Full solver including the learned selector | **91** | **1** |

The full solver accepted the old rules first (13 correct out of 14 chosen), then geometry (38/40), then objects (20/22). The remaining selections were the neural predictor (13/128) and the relational tree solver (7/196). The neural predictor alone solved 18 puzzles its predecessor missed and lost one earlier success. The learned selector gained one and lost two tasks against the fixed selection control. For practical use there is no demonstrated reason to prefer the learned selector yet.

### Evaluation boundaries

Development used ARC-AGI-1 training puzzles, plus the prior report of the original solver's performance on public ARC-AGI-1 evaluation. The first benchmark is a repeat measurement. Expert code and the selection policy were frozen before the new predictions were graded. No combined score uses an oracle to choose a correct result. prepare.py separates query answers from the inputs passed to solvers. The full archive contains answer keys for offline grading. No answer key is an input to the prediction routines. The cross-task router uses only development answers.

One development task shares the ARC-AGI-1 evaluation demonstrations and inputs for 070dd51e. It was excluded from router training. Removing this evaluation case leaves 90/399 for the new combined system, 15/399 for the old one. Six ARC-AGI-2 evaluation IDs appear in ARC-AGI-1 evaluation, although their exact inputs differ. Removing all six leaves 0/114. The overlap test compares identical demonstration content and IDs, not all potentially related puzzle families. These are local public evaluations. No official competition entry was submitted. Paired results in summary.json are wins, losses and exploratory exact binomial p-values. Public tasks are not a random sample of all reasoning problems.

## How it works

1. The original network learns from at most 48 sampled cells per puzzle using their immediate neighbors and normalized coordinates. The same growing.js implementation powers the new model. Its experiences now correspond to distinct combinations of selected properties. The original and new feature pipelines differ in sampling, representation and training schedule.
2. The spatial learner examines all example cells. It generates candidate attributes such as boundaries, connected regions, distances, visible colors in eight directions, frequencies and symmetries. Greedy information gain selects up to seven, penalizing splits that fragment the examples. A size heuristic maps positions across grids. Up to 96 frequent combinations become experiences, each with the majority color of its training cells. The network trains in forward and reverse order with local replay. Neighboring networks share gradients and each memory grows from two to four active hidden units. This is supervised selection over hand-designed attributes.
3. The geometry and object solvers search for transformations matching all demonstration outputs, including panel combinations, object selection, recoloring, regular patterns and symmetry. The tree solver learns from relational cell attributes on tasks whose demonstration dimensions are unchanged.
4. If no rule fits, complete training fit plus coverage of every query signature selects the spatial network. Otherwise a separate copy of the growing network learns to choose between the spatial network and the trees from 204 development puzzles with differing scores. It compares exact and partial cell accuracy on their held-out examples. When trees are unavailable the neural predictor is used. The fixed control uses trees whenever possible outside full coverage. The non-neural control substitutes weighted voting under that same fixed policy.

## Try it

The web app recalculates the features, trains the spatial network and predicts on-device. The combined solver panel uses recorded predictions made by the Python and JavaScript pipeline. The initial puzzle, 137f0df0, was selected to illustrate a neural success. It uses the number of visible foreground marks in four and eight directions. All failures are accessible in the selector. Editing the input or loading custom JSON switches to ungraded, live neural inference. The edited input has no saved answer. Running check-app.cjs in Node reproduced the selected features and predicted neural grids for all 520 tasks with zero mismatches.

After extracting, run from this directory. A Python HTTP server suffices for the browser demo.

    python -m http.server 8080 --bind 127.0.0.1 --directory app

Open http://127.0.0.1:8080/ in a modern browser. For the full system use Node 24 and Python 3.12 with the pinned dependencies.

    python -m pip install -r requirements.txt
    python predict.py sample.json
    python verify.py

For new puzzles use the format in sample.json. The full solver also accepts standard ARC JSON with test inputs. Any supplied test outputs are discarded by predict.py. The browser accepts up to eight pairs and eight queries. Color codes range from 0 to 9. Each dimension can be 1 to 30. Please avoid evaluating test grids that you have used as examples.

To retrain and rescore, use a fresh extracted copy. These commands overwrite results in the working copy.

    sha256sum -c solver.sha256
    bash run.sh
    python export.py
    node check-app.cjs

The data directory includes source archives, reproducible development outcomes for rebuilding the router, separated tasks and keys and all recorded expert outputs. The results directory contains task-level audits, final grids and summary metrics. The code is deterministic for the tested environment. It trains fresh networks from demonstrations rather than storing hundreds of separate checkpoints. The fresh sample test also reconstructs the across-task router.

## Credits

[ARC-AGI-1](https://github.com/fchollet/ARC-AGI), François Chollet, source commit 399030444e0ab0cc8b4e199870fb20b863846f34. [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2), ARC Prize, source commit f3283f727488ad98fe575ea6a5ac981e4a188e49. Public data under Apache 2.0. Data adapted by separating examples, queries and grading keys and converting to browser JSON. See app/LICENSE.txt and the included archives.
