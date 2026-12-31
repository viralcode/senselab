#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
mkdir -p web
python -u corpus.py | tee pairs.log
python -u learn.py | tee train.log
python test.py | tee test.log
python baseline.py | tee bm25.log
python stability.py | tee stability.log
node check.cjs | tee browser.log
