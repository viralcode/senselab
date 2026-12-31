# What changed in SenseLab 12

The clearest gain came from endpoint corrections. Learning which relationships are equivalent remains much harder. All figures below are local experiments on the existing FewRel data or explicitly labeled simulations. There is no matched LLM run or hidden leaderboard submission.

## Finding the two endpoints

The [joint pointer model](span.py) trained on 42,560 shuffled examples with 2,240 development examples. The older finder had all 44,800 training rows. Both models use entity annotations. For each of 11,200 pretokenized Wikipedia sentences from 16 unseen validation relations, the model must find the annotated pair without being told the category. Both boundaries and the head/tail order must match. This is a selected-pair task. Other plausible pairs can occur in the same sentence.

| Measure | Released finder | Joint finder |
|---|---:|---:|
| First endpoint exact | 3,451 | 5,351 |
| Second endpoint exact | 1,595 | 2,342 |
| Both exact, ignoring order | 664 | 2,191 |
| Both exact, correct order | 565 (5.04%) | 1,454 (12.98%) |
| Correct ordered pair among first five | Unmeasured | 4,783 (42.71%) |

The gain was 7.94 percentage points. A paired row bootstrap gives a descriptive 95% interval of 7.31 to 8.56 points. Related rows and a single base training seed limit this interpretation. A large score gap was unreliable. Even at a margin of 2, only 145 of 784 selections were exact. The demo does not display a confidence percentage.

[Training trace](train.log) · [Counts and margins](results.json) · [Scorer](score.py)

## Learning from corrections

This separate experiment gives the finder labeled spans from the validation domain. For each random seed we reserve 2,048 sentences and remove exact lowercase text duplicates of those sentences from the remaining query pool. Starting afresh from the base checkpoint for each training size, we update the finder for five passes with the indicated number of corrections. The other examples in the reserved pool are excluded. No relation category labels are used to update weights.

| Corrections | Mean exact pair accuracy over three splits |
|---:|---:|
| 0 | 13.02% |
| 32 | 13.60% |
| 128 | 15.89% |
| 512 | 23.23% |
| 2,048 | 35.73% |

These splits overlap and measure adaptation within the same domain. The exported adapted checkpoint is from the first seed (125), with 3,248 correct among 9,090 queries. Results on its support pool would be contaminated. [Per-split counts](feedback.json) · [Adaptation protocol](feedback.py)

## Measuring the whole retrieval pipeline

The strict column requires a correct ordered pair in the query, a correct ordered pair in its nearest other sentence, and matching reference relations. The loose column requires only the last condition. Neighbors are selected from the query pool. The similarity encoder does not know the category IDs. Identical contexts can occur.

| Pool and method | Loose matches | Strict matches |
|---|---:|---:|
| Full 11,200, old finder and connected encoder | 6,455 | 210 (1.88%) |
| Full 11,200, joint finder and connected encoder | 6,383 | 510 (4.55%) |
| Full 11,200, joint finder plus extra peer layer | 6,400 | 509 (4.54%) |
| Full 11,200, joint finder and word matching | 6,352 | 553 (4.94%) |
| Seed 125, 9,090 queries, joint finder and connected encoder | 5,101 | 404 (4.44%) |
| Same queries, adapted finder and connected encoder | 5,181 | 1,884 (20.73%) |
| Same queries, adapted finder and word matching | 5,243 | 2,002 (22.02%) |

For the old automatic baseline the new scorer returned 6,455 loose matches, three fewer than the historical report. The cause has not been isolated. All within-table comparisons use the same scorer per pool. With endpoints supplied, the original connected model matched 7,767 of 11,200, the extra layer 7,701 and word matching 8,141. The second layer learns from 26,679 training rows with repeated targets. It is an experiment, with no consistent advantage. Word matching here uses the parent system's weighted hashed context features, after the same entity masking.

[Domain counts](domain.json) · [Additional peer training and gradient check](peer.log) · [Full results](results.json)

## Five-way relation matching

We sampled 2,000 validation episodes with one query, five randomly selected distinct classes, and either one or five examples per class. Class assignment uses mean similarity to supports with equal credit for ties. Only the current episode contributes neighbors. The graph sees the query and supports together. The same sampled episodes are used for each model. Chance is 20%. These are custom validation episodes, not official FewRel test results.

| Endpoints | Method | One example | Five examples |
|---|---|---:|---:|
| Supplied | Word matching | 42.70% | 59.40% |
| Supplied | Connected | 45.10% | 60.00% |
| Supplied | Extra peer layer | 46.75% | 58.55% |
| Joint finder | Word matching | 36.75% | 52.65% |
| Joint finder | Connected | 40.55% | 54.20% |
| Joint finder | Extra peer layer | 41.65% | 53.30% |

The old automatic finder with the connected encoder got 42.15% and 55.45%. Better endpoints have not yet improved this particular metric. Episode scores can reward topic clues when the endpoints are wrong.

## Misleading evidence

In 100 simulated collections per condition there are 400 intended links and 1,200 possible cross-pair mistakes. Each cell below counts **intended / false** links. Direct updates and downstream grouping are scored separately. Each expression also has its own probe pair. The first two regimes reproduce the evidence structure from the previous experiment. No word meanings are available to distinguish systematic deception from consistent evidence.

| Shared evidence | Old updates | New updates | Old grouped probes | New grouped probes |
|---|---:|---:|---:|---:|
| 2 correct | 400 / 0 | 0 / 0 | 400 / 0 | 1 / 3 |
| 2 misleading | 0 / 400 | 0 / 0 | 0 / 400 | 1 / 3 |
| 4 correct | 400 / 0 | 400 / 0 | 400 / 0 | 400 / 0 |
| 5 correct plus 2 misleading | 400 / 400 | 400 / 0 | 223 / 215 | 400 / 0 |
| 3 correct plus 3 misleading | 400 / 400 | 0 / 0 | 133 / 304 | 0 / 1 |
| 4 misleading | 0 / 400 | 0 / 400 | 0 / 400 | 0 / 400 |

The new rule abstains on the original two-pair task, sacrificing all clean updates there. Four consistent false pairs still fool it. The support model also responds to unmatched pairs, so even a fixed overlap count can produce different decisions. In the browser, **False friends** intentionally demonstrates that owning and repairing can involve the same people and items. A manual block removes that update.

The learned gate was fit on 66,105 simulated candidate edges from 6,000 generated collections. A separate seed produced 11,047 candidates with nonzero overlap, including 5,286 true links. The old two-pair rule accepted 4,610 true and 2,986 false links. Requiring three and beating the strongest competitor accepted 2,786 true and 418 false. Adding the learned threshold accepted 1,360 true and 30 false (97.84% precision, 25.73% recall among nonzero-overlap positives). These are synthetic tradeoffs. The classifier is not a truth detector. The fixed rules alone can explain much of the improvement on the simpler controlled examples.

[Simulator](trust.py) · [Gate log](trust.log) · [Controlled cases](noise.cjs) · [Raw counts](noise.json)
