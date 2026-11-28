#!/usr/bin/env bash
# batch x 架构 x 精度 全量：3 架构 x 3 数据集 x batch{1,8,32} x 精度{3}
set -u
cd /home/ubuntu/pqqp-overlap

PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/batcharch logs_batch

run_one() {
  data=$1; arch=$2; dev=$3
  out="experiments/batcharch/${data}_${arch}.json"
  if [ -f "$out" ]; then
    echo "[skip] $out"
    return 0
  fi
  echo "[start] $data $arch on $dev $(date -Is)"
  $PY code/batch_arch.py --data "$data" --arch "$arch" --batches 1,8,32 \
      --precisions fp32,fp16,int8 --device "$dev" --out "$out" \
      > "logs_batch/${data}_${arch}.log" 2>&1
  echo "[done] $data $arch rc=$? $(date -Is)"
}

echo "BATCHARCH_START $(date -Is)"

(
  i=0
  for data in pathmnist octmnist bloodmnist; do
    for arch in r18 r50 vit; do
      [ $((i % 2)) -eq 0 ] && run_one "$data" "$arch" cuda:0
      i=$((i+1))
    done
  done
  echo "GPU0_DONE $(date -Is)"
) &
P0=$!

(
  i=0
  for data in pathmnist octmnist bloodmnist; do
    for arch in r18 r50 vit; do
      [ $((i % 2)) -eq 1 ] && run_one "$data" "$arch" cuda:1
      i=$((i+1))
    done
  done
  echo "GPU1_DONE $(date -Is)"
) &
P1=$!

wait "$P0" "$P1"

echo "ALL_DONE $(date -Is)"
ls -1 experiments/batcharch/*.json 2>/dev/null | wc -l
