#!/usr/bin/env bash
# 部署测量队列：9 个数据集 x resnet18 x 10 epoch，两张 4090 并行（每卡顺序执行避免显存竞争）
set -u
cd /home/ubuntu/pqqp-overlap

PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/deploy checkpoints logs

run_one() {
  data=$1
  dev=$2
  out="experiments/deploy/${data}_resnet18_s0.json"
  if [ -f "$out" ]; then
    echo "[skip] $data (exists)"
    return 0
  fi
  echo "[start] $data on $dev $(date -Is)"
  $PY code/deploy_measure.py --data "$data" --epochs 10 --device "$dev" --out "$out" \
      > "logs/deploy_${data}.log" 2>&1
  rc=$?
  echo "[done] $data rc=$rc $(date -Is)"
  return 0
}

echo "QUEUE_START $(date -Is)"

( for d in pathmnist dermamnist octmnist bloodmnist breastmnist; do run_one "$d" cuda:0; done ) &
PID0=$!
( for d in pneumoniamnist retinamnist tissuemnist organcmnist; do run_one "$d" cuda:1; done ) &
PID1=$!

wait "$PID0"
wait "$PID1"

echo "ALL_DONE $(date -Is)"
ls -1 experiments/deploy/*.json 2>/dev/null | wc -l
