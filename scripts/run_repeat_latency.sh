#!/usr/bin/env bash
# R2.4：同一 checkpoint 的重复测量（3 次独立构建+测量），用于给出延迟方差
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/repeat logs_repeat

for i in 1 2 3; do
  for cfg in "pathmnist r18" "pathmnist vit" "octmnist r18"; do
    set -- $cfg
    data=$1; arch=$2
    out="experiments/repeat/${data}_${arch}_run${i}.json"
    [ -f "$out" ] && continue
    echo "[start] $data $arch run$i"
    $PY code/deploy_sweep.py --data "$data" --arch "$arch" --img 28 --seed 0 \
        --variant dense --epochs 30 --precisions fp32,fp16,int8 \
        --bench-iters 500 --device cuda:$((i % 2)) --out "$out" \
        > "logs_repeat/${data}_${arch}_run${i}.log" 2>&1
    echo "[done] $data $arch run$i rc=$?"
  done
done
echo REPEAT_DONE $(date -Is)
