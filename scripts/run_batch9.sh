#!/usr/bin/env bash
# R2.6：batch x 架构扩展至 9 数据集（使用 train-only 归一化的 _tn checkpoint）
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/batcharch9 logs_batch9

DATASETS="pathmnist dermamnist octmnist bloodmnist breastmnist pneumoniamnist retinamnist tissuemnist organcmnist"

run_one() {
  data=$1; arch=$2; dev=$3
  out="experiments/batcharch9/${data}_${arch}.json"
  [ -f "$out" ] && { echo "[skip] $out"; return 0; }
  echo "[start] $data $arch on $dev $(date -Is)"
  $PY code/batch_arch.py --data "$data" --arch "$arch" --batches 1,8,32 \
      --precisions fp32,fp16,int8 --device "$dev" --out "$out" \
      > "logs_batch9/${data}_${arch}.log" 2>&1
  echo "[done] $data $arch rc=$? $(date -Is)"
}

(
  i=0
  for data in $DATASETS; do
    for arch in r18 r50 vit; do
      [ $((i % 2)) -eq 0 ] && run_one "$data" "$arch" cuda:0
      i=$((i+1))
    done
  done
) &
P0=$!
(
  i=0
  for data in $DATASETS; do
    for arch in r18 r50 vit; do
      [ $((i % 2)) -eq 1 ] && run_one "$data" "$arch" cuda:1
      i=$((i+1))
    done
  done
) &
P1=$!
wait "$P0" "$P1"
echo BATCH9_DONE $(date -Is)
ls -1 experiments/batcharch9/*.json 2>/dev/null | wc -l
