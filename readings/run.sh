#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ ! -f passages.json ]; then python restore.py; fi
python -u model.py > evaluation.log
python -u model.py --full > refit.log
python -u ablate.py > within.log
python report.py > report.txt
python demo.py
node check.cjs
