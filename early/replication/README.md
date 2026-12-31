# Reproducing the experience graph study

Jijo John, *Reciprocal Backpropagation and the Cost of Agreement in Experience Graphs*

This companion archive contains study code, individual results, checks and the two plots. It is separate from the arXiv source archive. No external datasets or pretrained weights are needed. The reference run used Python 3.12.16 and NumPy 2.3.5 on CPU. Analysis uses pandas 2.2.3 and Matplotlib 3.10.8. The small text experiment used Node.js 24.24.0 without npm packages.

## Inspect recorded results

Run from the extracted replication directory. Use a fresh Python environment.

```sh
python -m pip install -r requirements.txt
python summarize.py results
python analysis.py results
python mutual.py --check-only
python verify.py
```

The analysis regenerates the plots in the specified folder. Numerical summaries are in analysis.txt and summary.txt. The output names for the 50-world groups are listed below.

| Seeds | Files in results | Interpretation |
|---|---|---|
| 0 through 49 | training.csv and linear.csv | Per-world RMSE and fraction within 0.20 on rotations |
| 0 through 49 | inference.csv | Query-level distance, spread and memory after temporary changes |
| 50 through 99 | control.csv and constraint.csv | Fixed-weight blocked control and length-constraint check |
| 100 through 149 | pathway.csv | Query-level intervention with or without gradient through the first state |
| 150 through 199 | twist.csv and twist_adapt.csv | Nonlinear task and its temporary updates |

In the training files, mutual means learned routing with full gradients. The equal mode fixes uniform routing. Blocked cuts supervision into other networks' hidden and head weights but preserves their input derivatives and gate updates. The six_shared mode uses one shared network per command. In the intervention, stop removes the contribution of downstream disagreement through the intermediate state. The column radial stores the dot product of the initial intermediate state with the downstream disagreement gradient, repeated for every condition. Do not count repeated queries as independent observations.

## Repeat all experiments

These commands write fresh data under rerun. Use a lower job count for a smaller computer.

```sh
python mutual.py --jobs 4 --out rerun
python linear.py --jobs 4 --out rerun
python followup.py --jobs 4 --out rerun
python pathway.py --jobs 4 --out rerun
python nonlinear.py --jobs 4 --out rerun
python summarize.py rerun
python analysis.py rerun
node --test engine-test.js
node benchmark.js
node benchmark.js --json > rerun/predictions.json
```

The Python scripts share the data generator in experiment.py. Its standalone entry point is an earlier sequence experiment and is not needed to reproduce this paper. nonlinear.py substitutes the twist operator only inside the experiment workers. It leaves training inputs and endpoint supervision in the same format. verify.py checks derivatives against finite differences, with a fixed downstream input in the detached case. Bootstrap intervals resample whole worlds with a fixed pseudorandom seed. Small floating point differences can accumulate in nonlinear optimization.

The text tasks in benchmark.js are hand-constructed examples. All seeds reuse the same test questions. Correctness counts an abstention as a miss. The file predictions.json records all guesses, including withheld guesses. The JavaScript model uses a different textual representation from the rotation simulator.

Inspect the assumptions and results before making claims beyond these tasks.
