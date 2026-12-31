#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -u prepare.py | tee data.log
python -u transformer.py | tee tune.log
python topics.py | tee route.log
node routes.cjs | tee -a route.log
SL_THREADS=2 python -u plan.py | tee plan.log
python weights.py save
python pack.py
python lexicon.py
python -u evaluate.py | tee evaluation.log
python verify.py | tee checks.log
node test.cjs | tee -a checks.log
node samples.cjs
node samples.cjs --unfiltered
python recall.py
node recall.cjs | tee recall.log
python build.py
python report.py
