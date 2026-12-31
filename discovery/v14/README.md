# SenseLab 14 · Discovering relationships without group labels

**Jijo John** · [jijojohn.me](https://jijojohn.me)

Can two experience networks improve each other with no corrections, no group names, no support labels and no prescribed number of groups? This is a separate experiment extending [Lab 13](../v13/README.md). It does not change the persistent memory app.

**Finding.** The system formed useful groups. A single weighted average of nearby experiences performed at least as well as reciprocal backpropagation on matching the next sentence. Most of the improvement over raw similarity came from centering the features within the observation set. This result does not establish an advantage for training a network per experience.

## How the test works

We used the 11,200 FewRel validation sentences with annotated endpoints replaced by A and B, removing duplicate normalized masked sentences before drawing examples. The 16 relationship IDs were absent from Lab 13 projection training. Its encoder was pretrained and the projection used target-entity IDs as weak supervision. The validation corpus has been used before. This is label-free local learning on prior representations. It does not demonstrate learning from raw text without any prior knowledge.

Each draw has three to eight hidden reference groups, with an average of two, three or five observations per group. Counts vary within the draw. Labels control the sampler and scorer only. We hold back one new query per group. Each algorithm sees the same shuffled observations. It must cluster them first, then link each query to an observation. The query never contributes to the update, normalization or choice of group count.

The primary run has 1,800 draws across three seeds. Another 1,800 exclude queries with the same normalized text between the masked entities as any observation in that draw. That restriction does not remove every paraphrase. Scores average draws equally. Subjects can recur. The two runs reuse one public validation corpus. [Plan](protocol.md) · [Sampler and evaluation](benchmark.py) · [All results](results.json)

| Method | Grouping ARI | Next match | Different phrase ARI | Different phrase match |
|---|---:|---:|---:|---:|
| MiniLM cosine | .2854 | 60.64% | .2771 | 60.77% |
| Lab 13 projection | .3720 | 61.29% | .3688 | 60.54% |
| Centered MiniLM | .4274 | 65.09% | .4268 | 65.52% |
| Fixed centered mix | .4370 | 65.54% | .4433 | 64.97% |
| Neighbor average | .4368 | 66.14% | .4434 | 65.58% |
| One-sided gradient | .4339 | 65.99% | .4392 | 65.52% |
| Shuffled graph | .0125 | 64.90% | .0092 | 64.13% |
| Reciprocal training | .4345 | 65.87% | .4406 | 65.56% |

Adjusted Rand index (ARI) compares the entire partition against the reference groups, correcting for chance. One means a perfect partition. Next match is the fraction of queries whose nearest observation has the same reference relation. It does not test naming a relation, predicting a missing entity or explaining a concept. The shuffled graph's weak ARI despite reasonable next matches is one reason to track both.

Compared with neighbor averaging, reciprocal training changed next-match accuracy by −0.26 percentage points (paired draw bootstrap 95% interval −0.51 to −0.03). The corresponding difference on different phrases was −0.02 points (−0.45 to +0.36). These conditional intervals describe variation over sampled draws, not uncertainty across corpora, training seeds or pretrained models. In results.json, metric arrays are ARI, next match and predicted group count. Paired arrays contain the mean difference, lower bound and upper bound, each for ARI and next match.

## Additional test without label-based sampling

After the main evaluation we used consecutive nonoverlapping blocks of the shuffled, deduplicated pool. No class ID is read by this program until **after** fitting and predictions. In 172 blocks of 48 observations and 16 future queries, there were 115 queries whose relationship was missing entirely from the block. Forced nearest-neighbor matching must fail on them.

| Method | ARI | Correct next matches out of 2,752 |
|---|---:|---:|
| Raw MiniLM | .1471 | 1,086 |
| Centered MiniLM | .3029 | 1,158 |
| Fixed mix | .3104 | 1,171 |
| Neighbor average | .3058 | 1,174 |
| One-sided gradient | .3080 | 1,173 |
| Reciprocal training | .3081 | 1,172 |

The graph got two fewer correct than averaging. Their paired interval includes zero. The stream is a stronger sampling control, still using the same sentences. [Program](stream.py) · [Counts and intervals](stream.json)

## What learns

- Center the 384-dimensional MiniLM and 128-dimensional projected vectors separately, normalize, then concatenate at equal weight. Both views come from the same input and are correlated.
- For each observation build row-standardized cosine preferences over all other observations. Combine both views and both directions by geometric mean, then normalize each row. This makes a soft peer distribution without label lookup.
- For each observation, initialize a diagonal tanh network with 512 scales and 512 biases. Use five gradient steps to match the peer distribution with the cosine similarities of the networks' outputs. Penalize distance from the initial weights. Both ends of each edge receive derivatives. These are temporary local parameters, reset per draw. No new global checkpoint is needed.
- The one-sided control detaches the peer side and doubles the outgoing loss to approximate the gradient scale. This is a diagnostic update rule. Shuffling remaps the graph nodes with a cyclic shift. The averaging control blends 75% of the fixed vector and 25% of its peer mean, then normalizes.
- Every method uses average-linkage clustering with a similarity threshold of the observed pairwise mean plus 0.65 standard deviations. Future queries use the original observation centers and search the learned vectors directly. Group IDs are arbitrary, with no forced correspondence to named categories.

## Try your own sentences

From the repository's discovery directory, install the dependencies from [Lab 13](../v13/requirements.txt) plus SciPy and scikit-learn. We tested Python 3.12, SciPy 1.17 and scikit-learn 1.8. The parent downloader also fetches the FLAN files for Lab 13. Lab 14 inference only needs the MiniLM files and the included projection.

~~~sh
python v13/fetch.py
python v14/discover.py --query '[Nia] was born in [Kerala].' <<'INPUT'
[Maya] was born in [London].
[Jill] works at [Coast].
[John] works at [Nova].
[Sal] was born in [Ottawa].
INPUT
~~~

Supply 4 to 128 English observations. Brackets identify endpoints, in text order, without supplying relationship labels. The CLI returns all groups and the nearest observation under each of the three main methods. It always returns a match. A forced match is not proof of a shared meaning.

## Reproduce and build the portable demo

~~~sh
python prepare.py
python v14/encode.py
python v14/benchmark.py
python v14/stream.py
python v14/test_lab.py
python v14/build.py SenseLab14.html
python v14/check.py
~~~

The last check requires Node. The build includes the first six draws for each size from seed 12. It embeds masked texts and their two frozen vectors. JavaScript fits the local networks and computes the clusters and rankings on the device. The reference label descriptions are for display only. Of 95 example queries, only trial 8 query 3 gives different correctness for averaging and reciprocal training. It is deliberately shown first. The full benchmark is the relevant comparison.

The portable demo and Python agreed on the partitions and all 285 nearest matches across the three variants. Tests also cover order invariance, independence of draws, peer gradients, ARI agreement with scikit-learn and phrase exclusion. [FewRel license](../FewRel-LICENSE.txt)
