#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 LM_THREADS=1
if [ ! -f ../readings/passages.json ]; then python ../readings/restore.py; fi
python -c "from base import prepare; prepare()"
python route.py
python pack.py --unpack
python verify.py
python regression.py
node test.cjs
# Run the score calculation in memory and compare to the archived metrics.
python evaluate.py --check
