# SenseLab 15 experimental results

**Choosing informative experiments improved forecasts. The growing graph did not outperform the simplest neural control.** All results concern seven small, synthetic mechanisms. They do not establish general causal reasoning or language understanding.

## Primary experiment

See the [plan](protocol.md), [complete curves and world breakdown](results.json) and [reproduction commands](README.md#reproduce). There were 420 runs and 30,240 reports across seeds 200 through 229, seven worlds, two selection strategies and 72 observations per run. Within each seed, 12 pairs of configurations differed only on one selected input. Those 24 configurations were excluded from acquisition, learning, replay and growth. Each block selected 24 distinct settings from the other 40. All predictors on one path trained on the same transcript.

The following table uses graph-selected experiments. Each model made 5,040 final predictions. Brier score is mean squared error against the clean binary outcome and was the primary measure. Contrast MAE is the average absolute error in the predicted probability change when one control flips, compared with the true change. Lower is better for both. Accuracy uses a 0.5 threshold. Scores refer to the mechanism active during the last observation in each block.

| Predictor | Brier | Accuracy | Contrast MAE |
|---|---:|---:|---:|
| Nearest settings | 0.15482 | 78.13% | 0.29776 |
| Logistic regression with pair features | 0.12589 | 82.68% | 0.26601 |
| Single neural net | **0.11349** | **84.27%** | 0.23580 |
| Two linked nets | 0.12040 | 82.68% | 0.25148 |
| Six linked nets from the start | 0.17844 | 74.33% | 0.28245 |
| Growing with peer messages disabled | 0.13644 | 80.69% | 0.26459 |
| Growing with peer derivatives cut | 0.13455 | 80.89% | 0.26329 |
| Growing with reciprocal learning | 0.12965 | 81.67% | 0.25762 |
| Dense neural net | 0.12967 | 82.20% | 0.24951 |
| Small Transformer | 0.18456 | 72.96% | **0.22957** |

A single net has 93 parameters, two have 188 with their links and six have 588. A candidate temporarily adds 93. The graph kept 124 of 574 proposals, rejected 416 and finished with 34 pending. Its mean final membership was 2.59. The dense network has 576 parameters and the single-layer two-head Transformer has 609. Both receive the same 22 features and update counts as the neural graph, with AdamW and different replay draws. These controls approximate maximum capacity. They do not match average compute or optimizer settings. The Transformer here is a small predictor trained from scratch per run.

Paired mean Brier differences for the growing graph, with 95% seed bootstrap intervals, were as follows.

| Comparator | Graph minus comparator | Interval |
|---|---:|---:|
| Same graph with random selection | −0.01196 | [−0.01871, −0.00596] |
| Growing without peer messages | −0.00678 | [−0.00849, −0.00494] |
| Growing with peer derivatives cut | −0.00490 | [−0.00631, −0.00338] |
| Two linked nets | +0.00926 | [+0.00640, +0.01216] |
| Single neural net | +0.01617 | [+0.01230, +0.01997] |

Peer information helped within the growing design. Removing peer derivatives keeps the forward messages and direct updates but omits part of the chain rule. This is a diagnostic update and can change future growth and routing. The comparison cannot isolate the long-run contribution of each individual path.

## Follow-up after seeing the primary results

A mixture weighted by previous forecast quality was added after the primary experiment. The follow-up used 30 different seeds, 500 through 529, with the same seven families. They can share identical underlying rules. The three selection strategies produced 630 runs and 45,360 reports. See [metrics](fresh.json), [paired intervals](intervals.json) and [trained policy](policy.json).

| Experiment selection | Forecaster | Brier | Accuracy |
|---|---|---:|---:|
| Random | Three-model mixture | 0.12433 | 82.14% |
| Trained policy | Three-model mixture | 0.11169 | 84.42% |
| Curiosity | Growing graph | 0.12300 | 83.25% |
| Curiosity | Two linked nets | 0.11299 | 84.82% |
| Curiosity | Single neural net | 0.10910 | 85.30% |
| Curiosity | Three-model mixture in the demo | 0.10772 | 85.48% |
| Curiosity | Mixture excluding growing forecast | **0.10702** | **85.65%** |

Curiosity improved mixture accuracy by 3.33 percentage points over random selection, with a 95% interval of 2.26 to 4.50 points. Its Brier difference was −0.01661 [−0.02240, −0.01081]. The mixture's accuracy advantage over one network on the same data was 0.18 points [−0.22, +0.58]. Its Brier difference was −0.00138 [−0.00298, +0.00036]. Both include zero. Final forecast shares averaged 72.65% for one net, 15.95% for two and 11.40% for the graph. This requires training all three.

Removing the growing graph from the forecast while retaining its experiment choices **improved** Brier by 0.00070 [0.00014, 0.00128]. The uncertainty penalty for trusting new experts deserves further study. The browser retains all three predictors so the user can inspect their behavior.

The five policy weights were trained on seeds 1000 to 1047 using 4,032 groups of six branches, or 24,192 simulated alternatives. Each branch received a report. Reward measured the one-update improvement on eight clean training-only probe settings. This is privileged simulator feedback during policy training. The policy saw only the first 24 steps of each training world. Evaluation uses no clean oracle feedback for action choice. Curiosity still gave better point estimates.

## Additional checks on the same follow-up seeds

[Experiment selection and planning results](decisions.json) are exploratory. Fix the forecaster to one network and vary who chooses trials. Mean Brier was 0.12496 for random, 0.11060 for uncertainty alone, 0.10910 for graph curiosity, 0.10656 for single-network curiosity and 0.10556 for rule disagreement alone. Graph curiosity beat random sampling. Its differences from the other three selectors all had intervals spanning zero. Simple rules are competitive in these structured worlds.

Freeze the growing graph after 72 trials and start at each of the 24 withheld configurations. Choose two successive toggles or stays, with no feedback between actions. Score clean outcomes at steps 73 and 74, subtract 0.04 per toggle and discount the second step by 0.8. The changing circuit switches again before step 73. The maximum possible return is 1.8. Two-step search scored 1.48823, immediate greedy choice 1.48377 and uniform choice 0.65035. Search gained 0.00446 [0.00094, 0.00852] over greedy. The browser replans after each report, so its behavior can differ from this frozen test.

All intervals use 4,000 paired bootstrap resamples of entire seeds, retaining all worlds together. They are unadjusted for multiple comparisons. They quantify variation within this simulator suite. Neither additional seeds nor new combinations of six known inputs test transfer to unseen domains. The supplied sensor reliability, limited rule library, handcrafted features and simple one-step outcomes are important constraints.
