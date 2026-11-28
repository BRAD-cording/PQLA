#!/usr/bin/env bash
# C1 影响量化：train-only 归一化重训 3 个配置
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/normcheck logs_norm

run() {
  data=$1; arch=$2; dev=$3
  out="experiments/normcheck/${data}_${arch}.json"
  echo "[start] $data $arch on $dev $(date -Is)"
  $PY code/norm_check.py --data "$data" --arch "$arch" --device "$dev" --out "$out" \
      > "logs_norm/${data}_${arch}.log" 2>&1
  echo "[done] $data $arch rc=$? $(date -Is)"
}

echo NORMCHECK_START $(date -Is)
( run pathmnist r18 cuda:0; run pathmnist vit cuda:0 ) &
P0=$!
( run octmnist r18 cuda:1 ) &
P1=$!
wait "$P0" "$P1"
echo ALL_DONE $(date -Is)
ls -1 experiments/normcheck/*.json 2>/dev/null | wc -l
