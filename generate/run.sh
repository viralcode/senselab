#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 LM_THREADS="${LM_THREADS:-5}"
if [ ! -f ../readings/passages.json ]; then python ../readings/restore.py; fi
mkdir -p cache
python -u base.py 5 | tee train.log
cp cache/first.npz calibration.npz
python route.py | tee routes.log
LM_THREADS=1 python -u memory.py | tee memory.log
LM_THREADS=1 python verify.py | tee gradients.log
LM_THREADS=1 python -u evaluate.py | tee evaluation.log
python compare.py | tee comparison.log
python pack.py
python regression.py
node test.cjs | tee parity.log
node samples.cjs > samples.json
python table.py
