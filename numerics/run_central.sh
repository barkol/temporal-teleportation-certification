#!/bin/bash
# Main production runs. Each fast_sweep call writes its own
# logs/<stem>.log and logs/<stem>.pid and is resumable.
cd "$(dirname "$0")"
mkdir -p data logs
PY=${PYTHON:-python3}
$PY fast_sweep.py --d 3 --N 100000 --block 5000 --n_jobs 24 --out data/central_d3.npz
$PY fast_sweep.py --d 2 --N 20000  --block 5000 --n_jobs 24 --out data/central_d2.npz
$PY fast_sweep.py --d 4 --N 20000  --block 5000 --n_jobs 24 --out data/central_d4.npz
$PY fast_sweep.py --d 3 --N 100000 --mode hier --block 5000 --n_jobs 24 --out data/central_d3_full.npz
echo "ALL_DONE $(date)"
