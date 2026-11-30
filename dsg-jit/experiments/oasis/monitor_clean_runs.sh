#!/usr/bin/env bash
# Phase 2 step 2: extra clean EuRoC runs with export, so the monitor's false-alarm rate can be measured.
# Default: 30 per sequence (r10-r39) on MH01 and MH03, same image and config as Phase 1's clean runs (p1q.sh S1/S2),
# at most 3 ORB-SLAM3 runs at a time. Each run: ORB-SLAM3 (OASIS_EXPORT=1) -> record.json -> export check + gzip
# -> blind calibration estimate (calib_reestimate.py --modes blind), i.e. what monitor_baseline.py reads.
# Resumable: skips runs that already have calib_estimate.json.
#
#   ./monitor_clean_runs.sh [first_index last_index]      (default 10 39)
#   OUT=~/phase2/runs (default)                           log: $OUT/clean_runs.log
#   VENV=~/venvs/p2 if /data/tkocher/venv-p1 does not start (Python 3.12 removed in the 2026-11-21 reboot)
set -u
FIRST=${1:-10}; LAST=${2:-39}
X=/home/tkocher/repos/oasis-experiments; E=/data/tkocher/datasets/euroc; V=${VENV:-/data/tkocher/venv-p1}
OUT=${OUT:-$HOME/phase2/runs}; LOG=$OUT/clean_runs.log
export RESULTS_DIR=$OUT OASIS_EXPORT=1
export PYTHONPATH=/data/tkocher/p1export/pkg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
mkdir -p $OUT
stage() { echo "=== $(date '+%F %T') $*" >> $LOG; }

one() { # dataset stem nframes rid
  local d=$OUT/$4
  [ -f $d/calib_estimate.json ] && return
  if [ ! -f $d/record.json ]; then
    $X/run_oasis.sh $E/$1 $2 $4 EuRoC.yaml > /dev/null 2>&1
    python3 -I $X/phase2_eval_run.py $d --gt $E/$1/mav0/state_groundtruth_estimate0/data.csv --n-frames $3 \
      > $d/record.json 2> $d/eval_err.txt
  fi
  if [ -d $d/export ] && [ ! -f $d/export_check.txt ]; then
    python3 -I $X/orb_export.py $d/export > $d/export_check.txt 2>&1
    gzip -fq $d/export/*.csv
  fi
  $V/bin/python $X/calib_reestimate.py $d --modes blind 2>&1 | grep -v -i "warning\|cuda" >> $LOG
}

stage "start r$FIRST-r$LAST"
jobs=()
for k in $(seq $FIRST $LAST); do
  for spec in MH_01_easy:MH01:3682 MH_03_medium:MH03:2700; do
    IFS=: read -r name stem nf <<<"$spec"
    jobs+=("$name $stem $nf x${stem}_L0_clean_r$(printf %02d $k)")
  done
done
n=0; for j in "${jobs[@]}"; do one $j & n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait; done; wait
stage "export checks not passed: $(grep -L PASS $OUT/x*_L0_clean_r*/export_check.txt 2>/dev/null | wc -l)"
stage "ALL DONE"
