#!/usr/bin/env bash
# Formal runs: all four conditions for one method on the first N images of test_ids.txt
# (SwinIR also runs the 4-4 x16 ablation). Running the same command again resumes:
# images already listed in a run's metrics.csv are skipped.
#
#   ./run_all.sh dip 30
#   ./run_all.sh swinir 100 --device cpu
set -euo pipefail

method=$1
n=$2
shift 2
extra=("$@")
ids=$(head -n "$n" test_ids.txt)

run() {
  # ${extra[@]+...} keeps an empty array working under set -u in macOS bash 3.2
  "${PYTHON:-python}" run.py --method "$method" --ids $ids --resume "$@" ${extra[@]+"${extra[@]}"}
}

run --condition clean
run --condition low
run --condition high
run --scale 16
if [ "$method" = swinir ]; then
  run --scale 16 --swinir-cascade 4-4
fi
