#!/usr/bin/env bash
# Run one method on the first N test images (all four conditions) with the unchanged run_all.sh,
# log GPU use every second, then run the integrity check. Meant to be started inside tmux.
#   ops/run_method.sh <siren|dip> <N>
# Progress: tail -f logs/<method>_<N>.log     Status: cat status/<method>_<N>.status
set -uo pipefail
cd "$(dirname "$0")/.."
method=$1
n=$2
tag=${method}_${n}
mkdir -p logs status
export PYTHON=${PYTHON:?set PYTHON to the venv python}
export TORCH_HOME=${TORCH_HOME:-/workspace/torch_cache}

echo "RUNNING since $(date -u +%FT%TZ)" > "status/$tag.status"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 1 \
  >> "logs/gpu_$tag.csv" &
smi=$!
{
  echo "$(date -u +%FT%TZ) START PYTHON=$PYTHON ./run_all.sh $method $n"
  ./run_all.sh "$method" "$n"
} 2>&1 | tee -a "logs/$tag.log"
code=${PIPESTATUS[0]}
kill "$smi"

"$PYTHON" ops/check_results.py "$method" "$n" > "logs/check_$tag.log" 2>&1
check=$?
if [ "$code" = 0 ] && [ "$check" = 0 ]; then
  echo "DONE $(date -u +%FT%TZ) run_exit=$code check_exit=$check" > "status/$tag.status"
else
  echo "FAILED $(date -u +%FT%TZ) run_exit=$code check_exit=$check" > "status/$tag.status"
fi
cat "status/$tag.status"
