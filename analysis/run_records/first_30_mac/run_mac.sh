#!/usr/bin/env bash
# Mac formal runs at commit 2001bb9, CPU only. Calls run.py unchanged, one process at a time.
#   records/run_mac.sh <bicubic|swinir|swinir-ablation> <number of test images>
set -euo pipefail
cd "$(dirname "$0")/../../.."          # project root
ROOT=results/mac_2001bb9_PENDING_CROSS_DEVICE_VALIDATION
what=$1
n=$2
ids=$(head -n "$n" test_ids.txt)
[ "$(git rev-parse HEAD)" = 2001bb927e786203de1f934f1a459fc4709f221a ] || { echo 'wrong commit'; exit 1; }

run() {  # run <output dir> <run.py args...>
  out=$1
  shift
  cmd=(.venv/bin/python run.py "$@" --ids $ids --device cpu --output "$out" --resume)
  echo "$(date -u +%FT%TZ) START ${cmd[*]}" >> "$ROOT/logs/commands.log"
  start=$(date +%s)
  "${cmd[@]}"
  echo "$(date -u +%FT%TZ) END   $out  wall_s=$(( $(date +%s) - start ))" >> "$ROOT/logs/commands.log"
}

case $what in
  bicubic|swinir)
    run "$ROOT/main/${what}_clean_x8"  --method "$what" --condition clean
    run "$ROOT/main/${what}_low_x8"    --method "$what" --condition low
    run "$ROOT/main/${what}_high_x8"   --method "$what" --condition high
    if [ "$what" = swinir ]; then
      run "$ROOT/main/swinir_clean_x16_2-8" --method swinir --scale 16 --swinir-cascade 2-8
    else
      run "$ROOT/main/bicubic_clean_x16" --method bicubic --scale 16
    fi
    ;;
  swinir-ablation)
    run "$ROOT/ablation/swinir_clean_x16_4-4" --method swinir --scale 16 --swinir-cascade 4-4
    ;;
esac
