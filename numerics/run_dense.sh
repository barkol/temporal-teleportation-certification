#!/usr/bin/env bash
# Fixed-scheme sweeps with full configurations (TSR, TNR, V_NSIT).
# Sequential, so that each job gets all cores; every sweep writes checkpoints and resumes.
set -u
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1
PY=${PYTHON:-python3}; JOBS=${JOBS:-28}
run () {  # d N
  local out="data/MC_d${1}_full_adapted.npz"
  echo "---- d=$1 N=$2 -> $out  $(date) ----"
  $PY fast_sweep_published.py --d "$1" --mode full --N "$2" --n_jobs "$JOBS" --out "$out" \
    && echo "OK d=$1 $(date)" || echo "FAIL d=$1 rc=$? $(date)"
}
run 3 1000000
run 2 1000000
run 4 1000000
run 5 56000
echo "==== ALL DONE $(date) ===="
