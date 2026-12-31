# Can related experiences teach each other?

A small reproducible experiment with 30 growing neural networks. Each represents one recorded experience. A common command links two experiences in both directions. Backpropagation crosses those links and updates hidden and output weights inside the participating networks.

## Run the demo

Use Python 3.10 or later with NumPy. The recorded runs used Python 3.12.16 and NumPy 2.3.5 on CPU. No external data or trained model is needed.

```sh
python -m pip install numpy
python demo.py
python demo.py --training mutual --seed 7
python mutual.py --check-only
python summarize.py
```

The demo trains from scratch, asks a new question, prints the participating networks and their collective predictions, then reveals the correct endpoint. The check isolates two directions of influence and numerically verifies derivatives. The summary reads the included CSV files.

## The experiment

A simulated device applies six unknown rotations to 3D unit vectors. Each world has fresh rotations, data, ordering and initialization. An experience contains one starting position, one command or an ordered pair of commands, and the resulting position. The intermediate position is hidden.

The model first sees one example per command, then 24 distinct ordered pairs. Six other ordered pairs are withheld throughout training. Self-pairs are excluded. Each command appears in nine observations. The model knows which commands are present and their order. It has to infer their effects. We give it the grouping rule, so this tests learning through relationships and leaves discovery of relationships open.

Every observation adds one private network with a tanh hidden layer and a separate output head for each command occurrence. Its four hidden neurons grow to eight after five more arrivals. Arrays reserve space in advance. Inactive units have zero output weights, and switching them on initially leaves predictions unchanged. Width growth follows a schedule. It does not measure experience quality.

For a recorded step, networks mentioning that command predict displacements for the same input. The receiving network combines the displacements with a weighted sum and adds it to the input position. For a sequence the second step uses the first step's predicted position. One squared error on the final endpoint trains both steps through the chain rule. Each experience contributes its own error and receives gradients from related experiences. Simultaneous updates avoid order-dependent loops. The graph has reciprocal connections even though each individual computation has a forward order.

For example, if A saw commands 0 then 3, and B saw commands 3 then 1, both are sources for command 3. The error on A changes B's internal weights, and B's error changes A's. A third network for commands 5 then 4 has no direct path from either loss. It can still receive updates from its own loss or other neighbors.

All training modes use the same sequence of observations, full replay of the observations seen so far, 25 Adam steps per arrival and learning rate 0.012. This is 750 updates, not one update per example. For a new question there is no trained receiving network. In all 30-network modes, each relevant network votes equally at each step. The learned weights are specific to recorded receivers. This difference between training and prediction may disadvantage learned links.

## Results

The main comparison uses seeds 0 through 49. In each world the six unseen command pairs run from 128 fresh starting positions each. The 38,400 queries per method share training worlds. We compare paired worlds, not 38,400 independent runs. Error is Euclidean distance to the endpoint. The table averages root mean squared errors across worlds. The last column uses a chosen distance cutoff of 0.20 on the unit sphere, measured in 3D coordinates.

| Training method | Mean held-out RMSE ↓ | Within 0.20 ↑ |
|---|---:|---:|
| Private networks trained separately, pooled at test | 0.7124 | 0.85% |
| Randomized groups with learned links | 0.7803 | 1.63% |
| Learned links, blocked gradients into peer weights | 0.6710 | 2.84% |
| Learned links, mutual gradients | 0.3202 | 25.70% |
| Equal links, mutual gradients | 0.0677 | 98.47% |
| Six shared networks, one per command | 0.1315 | 93.70% |

**The strongest comparison is learned links with and without gradients through peers.** Only the path into other networks' parameters changes. Both allow messages, input derivatives and updates to the receiver's link weights. Mutual training lowered mean RMSE by 52.3% and won in all 50 worlds. The paired reduction was 0.351 with a 95% bootstrap interval of 0.324 to 0.377, resampling worlds.

Equal weights worked well because the commands had identical meanings across examples. Equal links gave smaller mean RMSE than six shared networks but won in only 17 of 50 worlds. The shared model had better median RMSE (0.0478 versus 0.0555) and occasional large errors. The paired 95% interval for that mean improvement spans zero. The shared model uses 288 active parameters, compared with 1,836 for equal links or 2,322 including learned link logits. This study does not establish that every experience needs its own network.

## What happens during a question?

Each query starts with fresh copies of the trained weights. Only networks touching the requested commands can change. Stored endpoints supply replay feedback and a penalty discourages drift from the original weights. For each of 1,200 questions per model (the first four fresh starts per held-out pair and world), the benchmark compares a frozen answer with 12 steps of replay or replay plus agreement. The latter also penalizes squared deviations from the group mean at each stage. The final-stage penalty propagates through the first stage. The answer key stays outside the optimizer.

| Training | Method at query time | Mean endpoint distance ↓ | Mean peer spread ↓ |
|---|---|---:|---:|
| Learned links | Frozen | 0.2971 | 0.6189 |
| Learned links | Replay | 0.2968 | 0.6192 |
| Learned links | Replay and agreement | 0.4517 | 0.1494 |
| Equal links | Frozen | 0.0593 | 0.9109 |
| Equal links | Replay | 0.0585 | 0.9109 |
| Equal links | Replay and agreement | 0.3989 | 0.1684 |

Peer spread is the root mean squared distance of the individual proposals from their step mean, across both steps. For the equal-link model, spread decreased while error increased on 1,187 of 1,200 questions. A good combined prediction can use individual contributions that cancel one another's errors. Pressuring each contributor to reproduce the group answer can destroy that balance. The two extra objectives have different scales, so this is evidence about these particular updates, not all forms of agreement.

## Fresh-world follow-up

Seeds 50 through 99 provide a separate check. One experimenter-supplied rule fits every stored example. A rotation preserves distance from the origin. The program checks this observation against memory, then backpropagates deviations in the two collective positions through the relevant networks. A simple comparison just normalizes the final prediction to the starting length. Neither uses the true test endpoint.

| Training | Frozen mean distance | Replay only | Replay plus length rule | Normalize final answer |
|---|---:|---:|---:|---:|
| Learned links | 0.2957 | 0.2956 | 0.2874 | 0.2776 |
| Equal links | 0.0693 | 0.0687 | 0.0644 | 0.0607 |

The collective rule improved mean distance slightly, but the simple correction did better. This rule is specific to the simulator. An additional equal-link training control with peer gradients blocked became unstable at the same learning rate (mean RMSE 7.96). It is included in control.csv and excluded from the primary estimate of improvement. With equal links and mutual training, mean RMSE was 0.0791 on these new worlds.

## Reproduction and files

```sh
python mutual.py --jobs 4 --seeds 50 --queries 4 --out rerun
python followup.py --jobs 4 --seeds 50 --out rerun
python summarize.py rerun
```

- mutual.py implements the reciprocal graph, manual gradients, query-time learning, tests and main comparison.
- experiment.py provides the data generator and six-network baseline. Its standalone run is an earlier, separate experiment with sequence-specific corrections and one-way links.
- followup.py tests the length rule and the additional blocked control on new worlds.
- results/training.csv and results/control.csv store scores per world. results/inference.csv and results/constraint.csv store per-question results. The query subsets reuse starts within each world.
- results/checks.txt and results/summary.txt contain the numerical checks and tabulated results.

The experiment assumes clean, known command identities, noiseless endpoints and full replay. Memory and compute increase with every example. The next useful test would introduce ambiguous command identities and noisy evidence, then ask whether the networks can learn which connections to trust with a fixed memory budget.
