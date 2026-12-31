# How Agreement Updates Move Correct Ensemble Predictions

This archive includes the simulation, trained-model reconstruction from seeds, interventions, per-query results and plots for the research draft by Jijo John ([jijojohn.me](https://jijojohn.me)).

The neighboring image_experiments directory contains a separate image training and evaluation pipeline. The joint project README maps the follow-up studies to appendices A through C.

## Run from this folder

Use Python 3.12 and a writable folder. The supplied runs used Python 3.12.16 on a CPU with float64. After setup the scripts need no network, data downloads or GPU. Use a normal Python interpreter with assertions enabled.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python verify_run.py
    python verify_run.py --full --jobs 4

On Windows, use py -3.12 -m venv .venv and .venv\Scripts\Activate.ps1 in PowerShell. The quick check tests all four derivatives by 120 directional differences in total and reruns one complete rotation world (432 rows). The full check generates a new rerun-* directory, trains the synthetic worlds, compares nine CSVs to results/ and regenerates both PDF figures plus report.txt. It leaves the reference files intact. Lower --jobs to 1 if needed. The comparison allows absolute error 1e-9 and relative error 1e-7. Numerical variation across libraries can accumulate with optimization. Investigate differences before making claims.

## Reading the data

- rot.csv uses seeds 100 through 149 and 24 queries per world. twist.csv uses seeds 150 through 199 and six queries per world. Each query starts from the original weights. Pair and query indices refer to the held-out cycle and the test starts generated for that seed.
- The code column takes -1 for frozen prediction and 0 for replay with a proximity penalty. Add 1 for the first direct head (A), 2 for the second (B), 4 for direct hidden weights (H), 8 for the upstream state derivative (S). Thus 7 has no S, 8 has only S, 15 is full agreement. Code 16 uses the matched-spread control on the replay weights. Error is Euclidean distance to the true endpoint. Mid is the length of the intermediate state. Spread pools deviations within both stages. Memory is RMSE across the 30 stored endpoints.
- ambiguity.csv evaluates all nine second-stage members separately. Member and diversity are mean squared distances from the target and from their mean, respectively. Their difference equals the squared distance of the ensemble from the target. This run uses the unsplit agreement gradient and a separate loop to score members. report.py cross-checks it against rot.csv.
- freeze.csv uses the first start only. Weight 0 means replay and 1 means agreement. Names A, B, H denote literal freezes for both losses. Names beginning with norm omit an auxiliary path and rescale the remainder to the original auxiliary norm at each step. These are separate interventions.
- holdout.csv evaluates a new set of rotation worlds (seeds 200 through 249). Columns c0, c7, c8, c15 match the mask codes. The last columns test the one-step drift formula and norm-matched control.
- capacity.csv compares the graph (pool) with 51-unit shared networks at unit scale (wide) and scale 1/9 (scaled). Rotations use seeds 0 through 49. Twists reuse seeds 150 through 199. linear.csv has the rotation reference. These use 128 starts per held-out pair. RMSE takes the square root after averaging squared Euclidean distances within a world.
- All intervals resample 50 worlds as paired units with replacement, 5,000 times, NumPy default_rng seed 1234. The queries within a world are dependent. The initial and follow-up experiments are exploratory.

## Author checks before submission

1. Run python scalar_example.py for three numerical checks with no dependencies. Inspect the scalar example and Eqs. (3), (4) and (9) independently. Differentiate the two-member penalty with the upstream weight free and with it held fixed.
2. After running the full check, examine the new report.txt. For rotations, the means at codes 0, 7, 8 and 15 should round to 0.0496, 0.3724, 0.5580 and 0.3883. Compute (E15 - E7)/(E15 - E0) using unrounded values. This is a conditional recovery of about 4.7%. It does not divide the total error into independent causes.
3. Check both costs of code 16. Its query error equals code 0 and its spread equals code 15. Its stored-example RMSE is about 0.1009 versus 0.0130 for replay. For the fresh worlds compare mean c15 minus c7 with mean c8 minus c0.
4. Inspect the results with an independent implementation or collaborator before presenting them as independently verified. Check sources and the disclosure. This package makes no claim of human-like learning or superior sample efficiency.

## Individual commands

Run these only if you want separate steps. The original simulation modules experiment.py, mutual.py and nonlinear.py provide functions imported by these entry points. Their older standalone experiments use different protocols and are unnecessary here. In particular, do not run nonlinear.py into the same folder as factorial.py.

    python checks.py
    python factorial.py --jobs 4 --out rerun
    python ambiguity.py --jobs 4 --out rerun
    python freeze.py --jobs 4 --out rerun
    python holdout.py --jobs 4 --out rerun
    python capacity.py --jobs 4 --out rerun
    python linear.py --jobs 4 --out rerun
    python strength.py --jobs 4 --out rerun
    python confirm.py --jobs 4 --out rerun
    python sweep_report.py rerun
    python report.py rerun
    python figures.py rerun

To audit the supplied numbers without retraining, run python report.py results.

## Supervision and weight sweep

Run python sweep_report.py results to inspect Table 4 and the fresh twist check. The first start per world is shared over six pairs. The training mixture beta is the fraction of individual losses in the convex combination. Weight is the multiplier on both disagreement terms during adaptation. The cases with zero mixture and either endpoint weight match the same subset of the original path experiment. The confirm.csv results use a fresh 50 worlds after choosing 0.03 from the original twist sweep. Run python verify_run.py --full to regenerate the new simulations along with all earlier simulation tables. The code checks each training mixture with finite differences.
