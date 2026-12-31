#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/restore.py
(cd replication && python verify_run.py)
(cd memory && sha256sum -c SHA256SUMS && python verify.py && node check.cjs)
(cd bible && sha256sum -c SHA256SUMS && node check.cjs)
(cd speech && python audit.py && node check.cjs web)
(cd concepts && node facts-test.cjs)
(cd early/ExperienceLab && node engine-test.js && node cli-test.js)
