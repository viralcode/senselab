# Story memory results

The revised decoder assigned higher likelihood to held-out English story text. The ownership graph also changed which color the writer produced. These are separate tests. The graph uses explicit entity and object keys, a small learned update network and strong probability steering. The results do not establish an advantage over a conventional lookup table or general improvement in reasoning.

## Text prediction

Both decoders scored exactly the same first 62 whitespace-separated words from each of the 1,744 evaluation stories. The 526,212 visible characters exclude the tokenizer's leading space. We sum next-token negative log probabilities and divide by the number of characters because the tokenizations differ. Lower is better. Neither the topic planner nor ownership steering enters these scores.

| Decoder | Nats per character |
|---|---:|
| Previous release | 0.44522 |
| Repaired merges and refitted upper block | 0.30076 |

The loss fell **32.45%**. A paired bootstrap with 2,000 whole-story resamples gave a 95% reduction interval of 31.70% to 33.14%. This measures one training run on a familiar synthetic domain. We reused the earlier evaluation split and inspected examples during development. No human rating of coherence is implied. The smaller refit, initialization and tokenizer changed together. [Scores](heldout.npz) · [Evaluation](heldout.py) · [Examples side by side](samples.json)

## What the writer actually predicts

The same 128 prompts from [the earlier color test](../recall.json) ask about one of two characters. The first two columns below restrict scoring to the two named colors. The last two show whether the correct color was first among all 4,096 tokens. The topic planner is enabled throughout. These are raw rankings before any sampling filters.

| Probe | Previous two-choice | Revised two-choice, tracking off | Revised full vocabulary, tracking off | Revised full vocabulary, tracking on |
|---|---:|---:|---:|---:|
| Immediate | 33/64 | 37/64 | 11/64 | 64/64 |
| Two intervening sentences | 33/64 | 32/64 | 8/64 | 64/64 |
| Two handoffs, added here | Not measured | 24/32 | 22/32 | 32/32 |

With tracking on, the revised two-choice result is also 128/128 on the original test. The same graph can solve those simple prompts without peer connections. Those examples require no transfer. We deliberately targeted these patterns after observing earlier failures. Questions initially overwrote stored colors, which we corrected by excluding interrogative sentences from the event stream. The handoff result was 29/32 before we distinguished the name Will from the modal verb. [All choices](choices.json) · [Before the name fix](before-name-fix.json)

On the default kite prompt, the learned graph identified green. The decoder probability of the green token rose from 31.25% to 98.89% after the graph adjustment. With the same seed, the first generated word changed from red to green. Later sentences still confused the characters. All eight previous writing prompts and four new prompts are in [samples.json](samples.json).

## Where it breaks

The graph alone answered **15 of 24** manually written, more varied cases after the revisions. [All 24 prompts and predictions](stress.json) include failures on pronouns, swaps and multiple objects. The examples were written for this experiment. They are not a representative sample of natural dialogue.

On the template tests, the linked graph answered 320/320 direct transfers and 320/320 longer chains. Both the isolated network and cutting the trained edges at inference scored zero on those two groups. This difference is structurally expected because the other person's state is the only source of the missing color. A rule-based table could perform the same copy. On hypothetical events the linked model scored only 237/320, compared with 320/320 for the isolated control. The linked model abstained on all 83 misses in that group. Cases where the expected state is unknown are reported separately. [Grouped results](probe.json) · [Initial failures](first-run.json) · [Probe generator](probe.cjs)

The training data were expanded after inspecting the initial failures, including negatives and conditional phrases. The final [gradient check](train.log) follows one recipient's assigned probability to the previous sender gate and an unrelated object. A second training run confirmed the same deployed weights after fixing an indexing error in the diagnostic. The JavaScript state distributions agreed with PyTorch within 0.000001 on three eight-event traces.
