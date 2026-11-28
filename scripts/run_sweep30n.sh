#!/usr/bin/env bash
# 修复 C1 后的全量重训：train-only 归一化，30 epoch，3 架构 x 9 数据集 x 3 种子
set -u
cd /home/ubuntu/pqqp-overlap

PY=$HOME/miniforge3/envs/pqqp/bin/python
EPOCHS=30
mkdir -p experiments/sweep30n logs30n checkpoints

run_job() {
  data=$1; arch=$2; img=$3; seed=$4; variant=$5; dev=$6
  out="experiments/sweep30n/${data}_${arch}_i${img}_s${seed}_e${EPOCHS}_${variant}.json"
  if [ -f "$out" ]; then
    echo "[skip] $out"
    return 0
  fi
  echo "[start] $data $arch s$seed $variant on $dev $(date -Is)"
  $PY code/deploy_sweep.py --data "$data" --arch "$arch" --img "$img" --seed "$seed" \
      --variant "$variant" --epochs "$EPOCHS" --precisions fp32,fp16,int8 \
      --bench-iters 300 --device "$dev" --out "$out" \
      > "logs30n/${data}_${arch}_s${seed}_${variant}.log" 2>&1
  echo "[done] $data $arch s$seed $variant rc=$? $(date -Is)"
}

DATASETS="pathmnist dermamnist octmnist bloodmnist breastmnist pneumoniamnist retinamnist tissuemnist organcmnist"

echo "SWEEP30N_START $(date -Is)"

(
  i=0
  for data in $DATASETS; do
    for arch in r18 r50 vit; do
      for seed in 0 1 2; do
        [ $((i % 2)) -eq 0 ] && run_job "$data" "$arch" 28 "$seed" dense cuda:0
        i=$((i+1))
      done
    done
  done
  echo "GPU0_DONE $(date -Is)"
) &
P0=$!

(
  i=0
  for data in $DATASETS; do
    for arch in r18 r50 vit; do
      for seed in 0 1 2; do
        [ $((i % 2)) -eq 1 ] && run_job "$data" "$arch" 28 "$seed" dense cuda:1
        i=$((i+1))
      done
    done
  done
  echo "GPU1_DONE $(date -Is)"
) &
P1=$!

wait "$P0" "$P1"

# 2:4 稀疏在修好的模型上复核
(
  run_job pathmnist r18 28 0 s24 cuda:0
  run_job octmnist r18 28 0 s24 cuda:0
  run_job bloodmnist r18 28 0 s24 cuda:0
  run_job pathmnist r50 28 0 s24 cuda:0
  run_job octmnist r50 28 0 s24 cuda:0
) &
Q0=$!
(
  run_job bloodmnist r50 28 0 s24 cuda:1
  run_job pathmnist vit 28 0 s24 cuda:1
  run_job octmnist vit 28 0 s24 cuda:1
  run_job bloodmnist vit 28 0 s24 cuda:1
) &
Q1=$!
wait "$Q0" "$Q1"

echo "ALL_DONE $(date -Is)"
ls -1 experiments/sweep30n/*.json 2>/dev/null | wc -l
