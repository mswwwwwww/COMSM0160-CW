#!/usr/bin/env bash
# One GPU, one condition: DIP then SIREN on the first 100 test images with the unchanged 2001bb9 run.py.
# --resume keeps the 30 images already done and adds the other 70.
#   ops/run_gpu.sh <gpu index> <clean|low|high|x16>
set -uo pipefail
cd "$(dirname "$0")/.."
gpu=$1; cond=$2; tag=gpu${gpu}_${cond}
mkdir -p logs status
export CUDA_VISIBLE_DEVICES=$gpu TORCH_HOME=/workspace/torch_cache
PY=/workspace/env/bin/python
ids=$(head -n 100 test_ids.txt)
if [ "$cond" = x16 ]; then args=(--scale 16); else args=(--condition "$cond"); fi
echo "RUNNING since $(date -u +%FT%TZ)" > status/$tag.status
nvidia-smi -i "$gpu" --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 >> logs/gpu_$tag.csv &
smi=$!
code=0
for m in dip siren; do
  echo "$(date -u +%FT%TZ) START $m ${args[*]}" >> logs/$tag.log
  "$PY" run.py --method $m --ids $ids --resume "${args[@]}" >> logs/$tag.log 2>&1 || { code=$?; echo "$(date -u +%FT%TZ) FAILED $m exit=$code" >> logs/$tag.log; break; }
  echo "$(date -u +%FT%TZ) END $m" >> logs/$tag.log
done
kill $smi
if [ $code = 0 ]; then echo "DONE $(date -u +%FT%TZ)" > status/$tag.status; else echo "FAILED $(date -u +%FT%TZ) exit=$code" > status/$tag.status; fi
