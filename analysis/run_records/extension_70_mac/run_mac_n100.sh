#!/usr/bin/env bash
# Extend the Mac 2001bb9 runs from 30 to 100 test images. Same run.py calls as
# mac_2001bb9_PENDING_CROSS_DEVICE_VALIDATION/records/run_mac.sh, run from an exact
# `git archive 2001bb9` snapshot; --resume skips the 30 images already present.
set -euo pipefail
cd "$1"                                  # the 2001bb9 snapshot
ROOT=out
PY=<project root>/.venv/bin/python   # absolute path on the Mac, shortened here
ids=$(head -n 100 test_ids.txt)
run() {
  out=$1; shift
  cmd=("$PY" run.py "$@" --ids $ids --device cpu --output "$out" --resume)
  echo "$(date -u +%FT%TZ) START ${cmd[*]}" >> "$ROOT/logs/commands.log"
  start=$(date +%s); "${cmd[@]}"
  echo "$(date -u +%FT%TZ) END   $out  wall_s=$(( $(date +%s) - start ))" >> "$ROOT/logs/commands.log"
}
for m in bicubic swinir; do
  run "$ROOT/main/${m}_clean_x8" --method $m --condition clean
  run "$ROOT/main/${m}_low_x8"   --method $m --condition low
  run "$ROOT/main/${m}_high_x8"  --method $m --condition high
done
run "$ROOT/main/bicubic_clean_x16"     --method bicubic --scale 16
run "$ROOT/main/swinir_clean_x16_2-8"  --method swinir --scale 16 --swinir-cascade 2-8
run "$ROOT/ablation/swinir_clean_x16_4-4" --method swinir --scale 16 --swinir-cascade 4-4
echo "$(date -u +%FT%TZ) ALL DONE" >> "$ROOT/logs/commands.log"
