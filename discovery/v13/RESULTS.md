# SenseLab 13 evaluation

**The strongest improvement came from teaching a small decoder to copy evidence.** On the clean memory questions a conventional single-record retriever matched the full system. No experiment here establishes broad language understanding, a general truth detector or an advantage over a frontier model.

## Generated answers

The 76,961,152-parameter FLAN-T5-small model provides the decoder. The 22,713,216-parameter MiniLM encoder selects records by cosine similarity between questions. In each comparison we use the same decoder checkpoint and single-pass greedy decoding, allowing 20 generated tokens. A direct answer has no evidence. Retrieval supplies the nearest one or three reports. SenseLab feeds one report chosen by the evidence graph into the same prompt format. Identical prompts share cached generations. Exact match ignores case, repeated whitespace and terminal question marks, full stops and exclamation marks.

| Task and decoder | No memory | Retrieval, one | Retrieval, three | SenseLab |
|---|---:|---:|---:|---:|
| 160 Wikipedia-derived questions, frozen | 3 | 81 | 90 | 81 |
| Same, with adapter | 2 | 150 | 147 | 150 |
| 96 simulated questions, frozen | 0 | 35 | 35 | 47 |
| Same, with adapter | 0 | 54 | 72 | 72 |

The adapter is an exploratory addition made after observing copying failures. We trained 114,688 low-rank parameters for 64 batches of 16 examples. The 1,024 training prompts contain FewRel training endpoints and generated numbers. The answer occurs in the first note. The learning objective rewards copying that note. A strong score on this task says little about free-form generation or reasoning. No external LLM grades the output.

**Wikipedia.** We sampled ten cases per validation relation. Handwritten evaluation templates convert the annotated endpoints into a stored question and answer and a paraphrased query. The subject is repeated verbatim. No raw article reading or automatic span extraction is required. All 160 top records were retrieved correctly and each had a single answer. The graph had no dispute to resolve. This custom memory test is distinct from the FewRel leaderboard. Training and validation texts may be in the pretrained models' original data.

**Simulation.** The four groups below each have 24 random names. Input order is shuffled within each group of claims. When the question embeddings tie, conventional retrieval prefers newer records. Source trust is supplied to SenseLab, not included in the text-only retrieval prompt. The isolated and shared-network controls also receive trust.

| Evidence | Adapter + three retrieved | Adapter + graph |
|---|---:|---:|
| One clean claim | 24 | 24 |
| Two more reliable correct claims, one weak false claim | 1 | 24 |
| One reliable correct claim, two weak false claims | 24 | 24 |
| Two more trusted false claims, one correct claim | 23 | 0 |

The matching totals conceal different failures. The highest-trust isolated selector and shared graph without per-report tuning both chose the same 72 correct answers as the adapted graph. The last condition deliberately gives high trust to misleading sources.

[Benchmark program](benchmark.py) · [Frozen results](benchmark.json) · [Adapter results](with_adapter.json) · [Training trace](decoder.log)

## Persistence and chaining

The SQLite check retrieved 48/48 exact questions before and after inserting 512 unrelated records. After explicitly replacing half and reopening the database it retrieved 24/24 revised answers and 24/24 unchanged answers. This measures indexed memory, not whether a retrained Transformer avoids catastrophic forgetting. No language-model parameters change during this check.

In 24 invented station-to-leader tasks, the user provides both question templates. The first generated answer fills the second question. The chain stops on disagreement between the first answer and its stored evidence. The base decoder completed 8/24 and the adapter completed 23/24. The model never has to discover or plan the two steps.

## Evidence networks

We trained a shared initializer and readout using 18,000 simulated collections of one to eight reports. There are 2,000 evaluation collections from a different seed. Reports are mostly independent conditional on their trust, with occasional systematic bias. The local loss uses trust as a soft target. It does not see correctness labels during evaluation.

| Selector | Correct out of 2,000 |
|---|---:|
| Majority | 1,625 |
| Highest stated trust | 1,654 |
| Trust-weighted vote | 1,658 |
| Sum of supporting log odds | **1,686** |
| Isolated local readout after tuning | 1,587 |
| Shared signed graph before tuning | 1,678 |
| Graph with individual updates | 1,676 |

The individual updates did not improve accuracy here. With uniform trust the graph got 1,625 and with reversed trust it got 1,491. The isolated readout uses locally tuned weights and switches off peer messages at readout. It does not erase their influence on earlier updates. A separate derivative test confirms that a single output has nonzero gradients with respect to both supporting and opposing peer parameters. Connectivity does not establish usefulness.

[Graph results](beliefs.json) · [Voting controls](controls.json) · [Implementation](beliefs.py)

## Queries with no stored answer

The original similarity threshold allowed unrelated records into the prompt. A post hoc rule requires a shared distinctive term for non-exact queries. The initial audit used an additional 160 stored subjects and 160 absent subjects from the same validation domain. The second audit skips the first 20 eligible subjects per relation, then uses another ten stored and ten absent examples per relation with the same templates. We did not change the rule between audits.

| Audit | Missing accepted before | Missing accepted after | Stored accepted after | Exact generated from stored |
|---|---:|---:|---:|---:|
| Development | 101/160 | 9/160 | 160/160 | 151/160 |
| Next subjects | 109/160 | 5/160 | 160/160 | 152/160 |

Acceptance means the prompt would be sent to the decoder. It is not a measurement of the text it would generate for the missing cases. The subjects are distinct by design within each run. The question templates and corpus remain the same. Results should not be extrapolated to free conversation. The additional rule retained all 256 original in-memory probes.

[Initial audit](audit.json) · [Next subjects](fresh.json) · [Original query coverage](guard.json)

## Few-shot relation matching

We encoded 44,800 masked training sentences and 11,200 validation sentences. A 384-to-128 projection trained for ten passes with a contrastive objective, pairing contexts that share a target entity when possible. We used no category IDs for projection training. At evaluation, supplied endpoint spans and the local groups of support examples are given to the model. These are the same 2,000 custom five-way episodes as Lab 12, with one query per episode and 20% chance. The query never participates in the four local optimization steps. With a single example per group, there is no positive peer and those steps are skipped.

| Method | One example per group | Five examples per group |
|---|---:|---:|
| Lab 12 connected encoder | 45.10% | 60.00% |
| Frozen MiniLM nearest example | 50.45% | 66.50% |
| Frozen MiniLM group mean | 50.45% | **71.40%** |
| Trained projection | **52.55%** | 67.70% |
| Projection with local updates | **52.55%** | 68.05% |

The one-example improvement came from the projection, with no reciprocal update. In the five-example setting the local step gained 0.35 percentage points over projection alone, while the simpler MiniLM group mean did better. The Lab 12 comparison also changes the representation and access to pretraining. This is one exploratory run, not a causal attribution to the architecture.

[Scores](relations.json) · [Training trace](relations.log) · [Earlier experiment](../next/RESULTS.md)
