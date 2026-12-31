# Learning from corrected experiences

**Jijo John** · [jijojohn.me](https://jijojohn.me) · SenseLab 12

[Results and failures](RESULTS.md) · [Browser source](index.html) · [Original experiment](../README.md)

Can a network learn which two entities matter in a sentence and decide which experiences should teach each other? This experiment separates finding names, comparing relationships and allowing a weight update. An update can still be wrong.

## Run it

Open index.html in a checkout with the sibling scripts in place. Alternatively run these commands from the **discovery** directory. The portable HTML contains both trained finders, the context encoder, optional peer layer and support classifier. It needs a browser with JavaScript enabled and no network access.

~~~sh
python next/build.py SenseLab-Evidence.html
node next/test.cjs
node next/test.cjs --adapted
printf '%s\n' 'Marie Curie was born in Warsaw.' 'Ada Lovelace was born in London.' | node next/run.cjs --adapted
~~~

The browser starts with the adapted checkpoint. The command line defaults to the original split. Pass --refine to try the additional peer layer. Nearest indices in CLI JSON start at zero. Try **Mixed evidence**, then **Conflicting clues** and **False friends**. Blocking a link removes its direct reciprocal update, which can change other predictions through the shared graph. Blocking does not force a low similarity. Edits and blocks are local to the current session.

An automatic input has 3 to 36 tokens. Brackets set the endpoints in textual order. Only distinct, explicitly marked ordered pairs count toward the update threshold. Marking is a statement about the endpoints, not a factual check. Both guessed and marked lines still enter the similarity graph and the per-expression means. Each analysis starts again from the downloaded weights. The browser trains the temporary expression layers only. The larger correction experiment runs in Python.

## Model

1. **Joint entity finder.** Convolutions build contextual token states. A shared branch and two of four routed branches contribute at each token. The small dense implementation computes all four before mixing the selected two. A joint score over both starts and two conditional end distributions ranks non-overlapping pairs. A token loss provides extra supervision. The five best alternatives include the top candidate. Model size is 845,922 parameters.
2. **Connected experiences.** The original context encoder masks the two entities and exchanges messages with five neighbors. During the new peer experiment, a trainable gate and projection receive gradients through the local state and linked states. The original encoder is frozen in this stage. The loss rewards contexts with a common target entity among batches of different targets. This is a noisy proxy. It uses no relation vocabulary. The new layer is optional because it did not consistently improve retrieval.
3. **Update policy.** A small learned classifier scores overlap, fractions of each expression covered and strength of competing links. Training uses simulated corruption. It never reads word meanings. Direct tuning requires at least three marked pairs, strictly more evidence than the strongest rival, no reverse overlap, no user veto and a classifier score of at least 0.90. This score is not a calibrated probability that the relation is true. These rules limit which expressions train each other. They do not remove every path between them.
4. **Reciprocal learning.** For each accepted edge, two expression-specific diagonal tanh networks receive opposite error signals from the difference of their mean vectors. Backpropagation updates their individual scales and biases for 24 steps in the original [runtime](../runtime.js). There is one state per sentence and a shared encoder, with separate temporary parameters per expression. There is no separately stored full model per sentence.

## Reproduce

Tested with Python 3.12, CPU PyTorch 2.6.0, NumPy 2.3.5, SciPy 1.17.0 and Node 24. Use a fresh checkout for training because the commands overwrite checkpoints. [FewRel data and license](../FewRel-LICENSE.txt) and checksummed downloads follow the parent experiment. The development partition is the last 2,240 shuffled training sentences. The held-out validation pool has been used in previous work and is not a new hidden test.

~~~sh
cd discovery
python prepare.py
python raw.py
node prepare.cjs
node mention-data.cjs
python next/baseline.py
node auto.cjs
node next/input.js

# Skip these three fitting commands to evaluate the supplied base checkpoints
python next/span.py
python next/peer.py
python next/trust.py

node next/rank.cjs
python next/check.py
python next/score.py
node next/noise.cjs
node next/test.cjs

# Separate adaptation study. The first seed also exports adapted.js and query indices
python next/feedback.py
python next/domain.py
node next/test.cjs --adapted
~~~

The core evaluation uses the pretokenized corpus. Browser tokenization on new text can differ. The scoring programs use the original category IDs to sample evaluation episodes and measure outcomes. The training scripts never fit those IDs. In the correction experiment, only endpoint annotations from a reserved support pool are used for adaptation. Do not evaluate the adapted weights on the full validation set.

## Research influences

- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437) motivated the shared and routed branches. This is a small CPU experiment. It does not reproduce their training system or use their weights.
- [SpERT](https://arxiv.org/abs/1909.07755) motivated competition between spans within a sentence. This finder trains from scratch without BERT.
- [FewRel](https://aclanthology.org/D18-1514/) supplies the corpus. The custom tests here cannot be compared directly with official leaderboard scores.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) studies reinforcement learning for reasoning. We have no reliable automatic reward for the truth of arbitrary relationships and did not train an R1-style reasoning model.
