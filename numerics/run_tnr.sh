#!/usr/bin/env bash
# Fixed-scheme sweeps with TNR alone; checkpointed and resumable.
set -u
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1
PY=${PYTHON:-python3}; JOBS=${JOBS:-28}
$PY fast_sweep_published.py --d 3 --mode tnr --N 1000000 --n_jobs "$JOBS" --out data/MC_d3_tnr_adapted.npz
$PY fast_sweep_published.py --d 5 --mode tnr --N 100000  --n_jobs "$JOBS" --out data/MC_d5_tnr_adapted.npz
# short-time sweep at d = 3
$PY fast_sweep_published.py --d 3 --mode tnr --N 200000 --t_min 0.001 --t_max 0.3 --n_jobs "$JOBS" --out data/MC_d3_shortt.npz
