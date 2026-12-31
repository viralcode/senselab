#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work
export OPENBLAS_NUM_THREADS=1
(cd .. && python prepare.py)
SL_THREADS=5 python -u refit.py |tee refit.log
SL_THREADS=4 python -u heldout.py |tee heldout.log
node data.cjs |tee data.log
python -u train.py |tee train.log
node probe.cjs |tee probe.log
node compare.cjs |tee compare.log
node stress.cjs
node samples.cjs
python build.py work/SenseLab-Story-Memory.html
