#!/bin/bash
# Verify checkpoint/resume: run B is killed mid-way (by PID from the .pid
# file, process group, never by pattern), resumed, and its output must be
# byte-identical (sha256) to the uninterrupted run A with the same parameters.
set -u
cd "$(dirname "$0")"
mkdir -p cache logs
PY=~/anaconda3/bin/python
ARGS="--d 3 --N 20000 --block 2000 --n_anchor_t 5 --n_jobs 8"
LOG=logs/verify_resume.log
rm -rf cache/parts/resume_A cache/parts/resume_B cache/resume_A.npz cache/resume_B.npz
echo "== run A (uninterrupted) $(date)" | tee -a $LOG
$PY fast_sweep.py $ARGS --out cache/resume_A.npz --logdir logs >> $LOG 2>&1
echo "== run B, to be killed after ~4 parts $(date)" | tee -a $LOG
setsid nohup $PY fast_sweep.py $ARGS --out cache/resume_B.npz --logdir logs >> $LOG 2>&1 &
sleep 1
PID=$(cat logs/resume_B.pid)
echo "B pid=$PID" | tee -a $LOG
# wait until 4 parts exist, then kill the whole process group of B
for i in $(seq 1 600); do
  n=$(ls cache/parts/resume_B/ 2>/dev/null | wc -l)
  if [ "$n" -ge 4 ]; then break; fi
  sleep 0.2
done
kill -KILL -- -"$PID" 2>/dev/null || kill -KILL "$PID"
sleep 1
echo "killed B with $(ls cache/parts/resume_B/ | wc -l) parts present; alive? $(kill -0 $PID 2>/dev/null && echo yes || echo no)" | tee -a $LOG
echo "== resume B $(date)" | tee -a $LOG
$PY fast_sweep.py $ARGS --out cache/resume_B.npz --logdir logs >> $LOG 2>&1
echo "== compare" | tee -a $LOG
sha256sum cache/resume_A.npz cache/resume_B.npz | tee -a $LOG
if cmp -s cache/resume_A.npz cache/resume_B.npz; then echo "RESUME_OK: byte-identical" | tee -a $LOG; else echo "RESUME_FAIL" | tee -a $LOG; fi
