#!/usr/bin/env bash
# Progress log for a run started by run_method.sh: one line each time 5 more results are written,
# and a last line when the status file says DONE or FAILED. Reads results only.
#   ops/monitor.sh <method> <N>      ->  logs/progress_<method>_<N>.log
cd "$(dirname "$0")/.."
method=$1
n=$2
total=$((4 * n))
start=$(date +%s)
last=-5
log=logs/progress_${method}_${n}.log
while true; do
  count=0
  for f in results/${method}_*/metrics.csv; do
    [ -f "$f" ] && count=$((count + $(tail -n +2 "$f" | wc -l)))
  done
  state=$(cat "status/${method}_${n}.status" 2>/dev/null)
  if [ $((count - last)) -ge 5 ] || { [ -n "$state" ] && [[ $state != RUNNING* ]]; }; then
    elapsed=$(($(date +%s) - start))
    cost=$(awk "BEGIN {printf \"%.3f\", $elapsed / 3600 * 0.59}")
    echo "$(date -u +%FT%TZ) completed=$count/$total elapsed_s=$elapsed est_gpu_usd_since_monitor_start=$cost status=${state:-starting}" >> "$log"
    last=$count
  fi
  [ -n "$state" ] && [[ $state != RUNNING* ]] && break
  sleep 30
done
