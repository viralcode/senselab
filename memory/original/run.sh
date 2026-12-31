#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py
python solve.py dev nets neural,prior
python solve.py dev trees relations
for s in arc arc2; do
    node cells.cjs "$s"
    python solve.py "$s" nets neural,prior
    python solve.py "$s" trees relations
    python solve.py "$s" rules geometry,objects
done
node route.cjs arc arc2
python choose.py arc arc2
python score.py
