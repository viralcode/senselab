# What follows?

Jijo John · [jijojohn.me](https://jijojohn.me)

Can one network per passage help predict what comes next? The test gives a model 32 words from an unseen passage and 16 possible endings, all from the same work. One ending contains the next 32 words. This study is separate from the agreement manuscript.

[Try the offline demonstration](index.html) · [Complete results](report.txt) · [Edition and line manifest](sources.json) · [Training log](evaluation.log)

## Findings

We trained a shared scorer and local networks on 57,816 windows and evaluated 14,480 different windows. Each neural score below averages three initializations. Candidate sets and splits are fixed across models. A separate full-corpus refit uses 72,296 memories and is available for exploratory search. The held-out results come from the smaller training split.

| Model | First choice | Top five |
|---|---:|---:|
| Uniform random expectation | 6.25% | 31.25% |
| TF-IDF | 43.20% | 68.94% |
| Latent semantic cosine | 25.04% | 64.90% |
| Shared scorer alone | 44.89% | 76.04% |
| Isolated training, nearest memory | 44.83% | 76.34% |
| Isolated training, five memories | 44.95% | 76.27% |
| Within-work training links, five memories | 45.06% | 76.31% |
| Linked training, five memories | 45.08% | 76.31% |

Linked training improved first-choice accuracy over the shared scorer by 0.186 percentage points, with an approximate paired 95% interval of 0.085 to 0.292 points. Over isolated training with the same five-memory routing, the gain was 0.129 points (0.021 to 0.237). At top five the isolated single-memory model slightly led. These are small, task-specific differences.

**Does it help to connect works?** In a follow-up control, we returned each between-work training weight to the owner's network. All remaining weights and inference routing stayed fixed. Linked training gained just 0.023 points over that control (−0.037 to +0.083). We cannot attribute a reliable benefit to cross-work gradients. All models still share a vocabulary, projection and training corpus, so this comparison does not isolate all forms of transfer.

## Use the model

Open index.html in a browser, or serve the parent repository and select What follows? The demo computes 132 held-out examples using weights from seed 608 and stored text features. Each work has six sampled questions. Ranking happens in the browser. Grading is separate. This compact version can score only its included questions.

For the full index on Python 3.12, start in this directory.

~~~sh
python -m pip install -r requirements.txt
python restore.py
python verify.py
node check.cjs
python search.py "overcome anger with kindness and forgive your enemies" bible gita quran dhp
~~~

The search tool takes any English phrase and optional work keys. It scores every ending with the full-data model and prints the highest-scoring one from each requested group. Scores are uncalibrated. In [this example](example.txt) the Bible hit includes Exodus 34:6 on patience and mercy. The Buddhist passage compares restraint to controlling a chariot. The Gita choice shares a surface word but is a weak thematic match. This example was chosen after training and is outside the 16-choice benchmark. Inspect the edition before quoting. The model supplies no theological or historical judgment.

Run `bash run.sh` in a fresh checkout to train, recompute the cross-work control, rebuild the demo and reproduce the report. Allow several GB of RAM. This regenerates output files including linked.npz. To recreate the text from original downloads instead, run `python prepare.py` first. The original files are versioned by hash in sources.json. If a remote edition changes, use the archived normalized dataset. The top-level project has separate experiments and checkpoints.

## Design and checks

1. We take consecutive non-overlapping 64-word windows within the specified ranges and biblical books. The script drops incomplete tails, strips numbers and punctuation except internal apostrophes, filters some notes and headings, and removes exact duplicate windows ignoring case. References identify source ranges and may span several verses. Some editorial prose, annotations and headings remain. Rodwell's ordering differs from the standard surah order. The extraction skips the repeated opening formula where matched. Each work key is a sampling group. Four epic volumes are grouped under maha.
2. Split each group into consecutive blocks of around ten windows. Randomly hold out approximately one fifth of the blocks, at least two per group. No exact opening or ending repeats on the corresponding training side. Related passages and paraphrases may recur. The 15 distractors are sampled without replacement from the same group and split. Position is randomized. This measures recognition among random alternatives. More difficult distractors could change the ranking.
3. A training-only TF-IDF vocabulary and 32-dimensional truncated SVD provide the text features. A 5-input, 20-unit shared ReLU scorer uses TF-IDF cosine, shared term count, largest term contribution, latent cosine and log candidate vocabulary size. Each training opening has an independent tanh network. Its fixed input uses 16 latent components plus a constant, normalized together. Two units operate for the first epoch and four thereafter. Its 32 outputs score endings by dot product with their latent vectors. This changes the earlier Bible model's scalar candidate preference into a query-dependent vector.
4. Training mixes 45% of the owner's vector with 55% distributed over the five nearest other training openings in proportion to positive cosine. Without positive neighbors all mass stays local. In nine epochs, each 16-way cross-entropy sends derivatives through the transpose of that mixing matrix and through the original Sense Lab local gradient. Adam updates the shared scorer by minibatch. Local weights receive full-epoch updates. At evaluation, the model queries the five nearest training openings with no access to test labels. A query with no lexical match receives zero memory contribution. See verify.py for finite differences through the owner and a neighbor.
5. The full refit contains 14,170,156 trainable neural parameters and 361,480 directed peer edges. Of those, 94,307 cross work boundaries. They reflect lexical similarity, including shared language of translation. These are learned scoring networks with fixed routing, not a generative language model.
6. The report resamples test blocks within work in 4,000 paired draws after averaging seed outcomes. Intervals describe this split, conditioned on its candidates and trained models. Shared candidate pools induce dependence. Results do not cover other translations or all traditions. More than half of the test questions come from the Mahabharata. Giving each work equal weight changes linked first-choice accuracy to 34.63%. Small collections yield noisy estimates.

## Sources and results

The [World English Bible](https://ebible.org/engwebp/) and historical English editions listed below supply the text. Several groups are selections, commentaries, devotional works or literary adaptations. The corpus does not represent every religion or every part of these works. Source numbers identify the digital editions. The normalized extracts are research inputs and do not reproduce the formatting of those editions. Check source terms in your jurisdiction before reuse.

| Group | English edition | Train | Test | First | Top five |
|---|---|---:|---:|---:|---:|
| bible | [World English Bible • 66 books](https://ebible.org/Scriptures/engwebp_vpl.zip) | 9,440 | 2,360 | 50.42% | 78.19% |
| quran | [Qur’an • J. M. Rodwell](https://www.gutenberg.org/cache/epub/2800/pg2800.txt) | 1,962 | 492 | 23.51% | 55.56% |
| gita | [Bhagavad Gita • Edwin Arnold](https://www.gutenberg.org/cache/epub/2388/pg2388.txt) | 240 | 61 | 21.86% | 68.31% |
| upanishads | [Upanishads with commentary • Paramananda](https://www.gutenberg.org/cache/epub/3283/pg3283.txt) | 196 | 52 | 29.49% | 63.46% |
| dhp | [Dhammapada • F. Max Müller](https://www.gutenberg.org/cache/epub/2017/pg2017.txt) | 141 | 41 | 45.53% | 75.61% |
| tao | [Tao Te Ching • James Legge](https://www.gutenberg.org/cache/epub/216/pg216.txt) | 131 | 31 | 38.71% | 63.44% |
| analects | [Analects • James Legge](https://www.gutenberg.org/cache/epub/3330/pg3330.txt) | 343 | 94 | 31.56% | 63.48% |
| vedas | [Vedic hymns • selections in E. Wilson, ed.](https://www.gutenberg.org/cache/epub/12894/pg12894.txt) | 200 | 50 | 22.00% | 49.33% |
| avesta | [Zend-Avesta • selections in E. Wilson, ed.](https://www.gutenberg.org/cache/epub/12894/pg12894.txt) | 214 | 50 | 33.33% | 57.33% |
| buddha | [Life of Buddha • Samuel Beal](https://www.gutenberg.org/cache/epub/12894/pg12894.txt) | 858 | 211 | 36.02% | 64.61% |
| hebraic | [Hebraic Literature • selections and notes, M. Harris, ed.](https://www.gutenberg.org/cache/epub/14368/pg14368.txt) | 1,796 | 450 | 43.56% | 69.93% |
| mormon | [Book of Mormon • Joseph Smith](https://www.gutenberg.org/cache/epub/17/pg17.txt) | 3,352 | 840 | 43.97% | 75.71% |
| ramayana | [Ramayana • R. T. H. Griffith](https://www.gutenberg.org/cache/epub/24869/pg24869.txt) | 4,213 | 1,052 | 22.91% | 59.13% |
| maha | [Mahabharata I • K. M. Ganguli](https://www.gutenberg.org/cache/epub/15474/pg15474.txt) · [Mahabharata II • K. M. Ganguli](https://www.gutenberg.org/cache/epub/15475/pg15475.txt) · [Mahabharata III • K. M. Ganguli](https://www.gutenberg.org/cache/epub/15476/pg15476.txt) · [Mahabharata IV • K. M. Ganguli](https://www.gutenberg.org/cache/epub/15477/pg15477.txt) | 30,244 | 7,560 | 50.48% | 82.46% |
| egypt | [Egyptian Book of the Dead • P. Le Page Renouf and É. Naville](https://www.gutenberg.org/cache/epub/69566/pg69566.txt) | 771 | 190 | 39.65% | 69.30% |
| popol | [Popol Vuh • retelling by Lewis Spence](https://www.gutenberg.org/cache/epub/56550/pg56550.txt) | 45 | 22 | 6.06% | 54.55% |
| table | [Table-Talk of Mohammad • Stanley Lane-Poole selection](https://www.gutenberg.org/cache/epub/58426/pg58426.txt) | 85 | 20 | 43.33% | 85.00% |
| rumi | [Rumi • selections compiled by F. Hadland Davis](https://www.gutenberg.org/cache/epub/45159/pg45159.txt) | 112 | 31 | 32.26% | 55.91% |
| enoch | [1 Enoch • R. H. Charles](https://www.gutenberg.org/cache/epub/77935/pg77935.txt) | 472 | 121 | 44.90% | 75.21% |
| confessions | [Confessions • Augustine](https://www.gutenberg.org/cache/epub/3296/pg3296.txt) | 1,400 | 351 | 32.57% | 59.92% |
| imitation | [Imitation of Christ • William Benham](https://www.gutenberg.org/cache/epub/1653/pg1653.txt) | 755 | 191 | 21.82% | 60.91% |
| carus | [Gospel of Buddha • compilation by Paul Carus](https://www.gutenberg.org/cache/epub/35895/pg35895.txt) | 846 | 210 | 47.94% | 73.33% |

In report.txt the columns after the group and question count are TF-IDF, latent cosine, shared, isolated, pooled, within-work and linked. The same order applies to the macro averages. audit.npz holds query IDs, candidate IDs and ranks. within.npz adds the post-hoc control. examples.npz holds the browser subset. The all-data checkpoint and normalized text are stored in parts and compressed form with verification hashes.
