# SenseLab 15 | Learning by experiment

**Jijo John** · [jijojohn.me](https://jijojohn.me) · [Results](RESULTS.md) · [Evaluation plan](protocol.md)

Can a group of small networks find a useful experiment, predict its consequence and change what it believes? This lab makes each step observable. The strongest result was the benefit of choosing experiments over sampling them randomly. Adding predictors to the graph remains an open problem.

## Try the lab

Download [SenseLab15.html](SenseLab15.html) with GitHub's download button and open it in a JavaScript-enabled browser. It works locally. The separate index.html is a build template.

1. Select **Switchboard** and run **Auto ×24** with **Curiosity**. Inspect the trial chart and competing explanations. The current forecast already includes the latest report. The chart shows what the learner predicted before receiving each report.
2. In **Change one thing**, select an input from the leading hypothesis and click **Test both**. Both initial probabilities are saved before the first observation. The history also records each sequential prediction, so its second probability may differ after learning from the first trial.
3. Repeat in **Changing circuit**. The mechanism switches after trial 24 and returns after trial 48. Run one trial at a time around those boundaries. Look for confident errors, shifts in support and rejected networks. A single noisy measurement can mislead.
4. Try **Plan for success**. The graph scores 49 two-action sequences with up to one toggle per action. It executes the first action and can replan on the next trial. The score is predicted positive outcome minus 0.04 per toggle, discounting the second step by 0.8. In the drop test, positive means breakage.
5. Expand **Prediction history and connection weights**. Each world keeps a separate local history. Export the session to move devices or preserve up to 3,000 reports. Importing replays the chosen controls with deterministic reports and initial weights. Browser storage may be unavailable for local files.

The other worlds are a drop test, an invented grammar, seedling survival, moving a crate and cooperation. Each is a six-bit toy simulator with a single binary consequence. The browser uses seed 201 with all 64 settings available. The benchmark reserves 24 settings. A demo run therefore differs from a benchmark run.

## What learns

- **Forecast.** A network uses six signed inputs, 15 scaled pair products and a constant. Four tanh units feed one logit. A growing graph initially holds two 93-parameter networks. Up to three participate in a trial, selected by Hamming distance from an anchor experience and a running estimate of prediction quality.
- **Reciprocal learning.** Each active member adds a signed, learned fraction of each peer's logit. A weighted sum and sigmoid give the graph prediction. Backpropagation through the collective loss changes both directions of the connections and the weights inside each participating network. Routing is computed separately. The test suite compares every coordinate in a three-member graph against numerical derivatives.
- **Evidence.** The simulator reports a label and a known sensor reliability t. If the forecast is p, the modeled probability of a positive report is (1 − t) + (2t − 1)p. Training minimizes report log loss. Earlier observations are replayed from the last 12 and the entire history. Each network tracks recent errors, surprise and contradictions. Reliability is supplied to the learner and can be wrong in real applications.
- **Hypotheses.** Evidence reweights 162 predefined Boolean rules with a 0.94 discount on past log scores. The leading rules are candidate explanations. They may all be wrong. The displayed probability comes from the neural predictors. The rules guide experiment choice.
- **Exploration.** Curiosity favors settings where explanations split, neural members disagree or the forecast is uncertain. It discounts repeats. A separate five-weight policy was trained by trying six alternatives on cloned models and comparing improvement on a training-only panel. Random selection is also available.
- **Growth.** Three distinct surprising, high-trust settings within seven reports can trigger a proposal. A candidate trains separately and must lower average log loss by over 0.006 when blended at 35% on six later, previously unseen settings. Each comparison precedes the update. Candidates expire after 16 trials. The graph caps permanent membership at six. This requires new settings and eventually stops working in a finite world. A promoted member's actual routing can differ from its trial blend.
- **Final prediction.** A single network, two linked networks and the growing graph all train on the same reports. Their mixture starts with logits 0, −1, −2. Each logit becomes 0.985 times its previous value minus 1.4 times the latest pre-update log loss. A softmax gives the displayed shares. The growing graph selects curious experiments even when it has a small forecast share.

## Language and sensors

Run the optional desktop interface with Python 3.11 or 3.12. From the repository's discovery directory run `python3.12 v15/start.py`. In the extracted distribution run `python3.12 start.py`. Windows users can use `py -3.12`. The launcher creates an environment, installs dependencies, verifies about 385 MiB of external weights and starts a server on 127.0.0.1. Leave several GB free. Stop with Ctrl+C.

Ask “What was the last reported result?” or “How many experiments have run?” MiniLM matches the question to one of seven live facts. FLAN-T5-small with the SenseLab 13 adapter generates a short response when the match clears a threshold. Compare the response with the displayed evidence. The language weights stay frozen. Neither language model selects trials or supplies the forecast.

PNG cards and WAV pulses encode the six controls. Their decoders recover bits from known formats. Arbitrary image and speech recognition, unrestricted dialogue, and discovering new causal variables in real data remain outside the experiment.

## Reproduce

Use Node 24 and Python 3.12. Benchmarks need NumPy 2.3.5 and PyTorch 2.6.0. No GPU or language model download is needed. Run these commands from discovery, or from the extracted package root.

```sh
python3.12 -m venv .bench
. .bench/bin/activate
python -m pip install numpy==2.3.5 torch==2.6.0
node v15/test.js
node v15/benchmark.js
python v15/evaluate.py
node v15/policy.js
python v15/intervals.py
node v15/decisions.js
python v15/build.py SenseLab15.html SenseLab15.zip
```

The simulators generate the data locally. The benchmark and policy scripts overwrite generated transcripts under work and refresh the JSON tables under v15. Floating point results can vary by platform. The shipped policy weights are in policy.json. The per-world neural networks initialize on first use and learn live.

## Research context

The implementation explores sparse expert routing, learning from group-relative outcomes, memory, disagreement and planning at small scale. It does not reproduce the training algorithms or performance of the following systems.

- [DeepSeek-V3](https://arxiv.org/abs/2412.19437) and [DeepSeek-R1](https://arxiv.org/abs/2501.12948). SenseLab uses a hand-designed router and directly differentiates expected reward over six scored branches. There is no large language model reinforcement learning stage.
- [Plan2Explore](https://proceedings.mlr.press/v119/sekar20a.html) and [DreamerV3](https://arxiv.org/abs/2301.04104). The lab uses disagreement and short lookahead over known toggle transitions. It learns immediate consequences and has no learned latent transition model.
- [Titans](https://arxiv.org/abs/2501.00663) and [Lifelong language pretraining with distribution-specialized experts](https://arxiv.org/abs/2305.12281). Here, memory consists of replay, recent predictions and online parameter changes. Growth is conditional on prospective prediction scores.
