#!/usr/bin/env bash
# 部署扫描队列：架构 × 分辨率 × 种子 × 稀疏，双卡并行
set -u
cd /home/ubuntu/pqqp-overlap

PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/sweep logs checkpoints

run_job() {
  data=$1; arch=$2; img=$3; seed=$4; variant=$5; dev=$6
  out="experiments/sweep/${data}_${arch}_i${img}_s${seed}_${variant}.json"
  if [ -f "$out" ]; then
    echo "[skip] $out"
    return 0
  fi
  iters=500
  [ "$img" -ge 128 ] && iters=200
  echo "[start] $data $arch i$img s$seed $variant on $dev $(date -Is)"
  $PY code/deploy_sweep.py --data "$data" --arch "$arch" --img "$img" --seed "$seed" \
      --variant "$variant" --epochs 10 --precisions fp32,fp16,int8 \
      --bench-iters "$iters" --device "$dev" --out "$out" \
      > "logs/sweep_${data}_${arch}_i${img}_s${seed}_${variant}.log" 2>&1
  echo "[done] $data $arch i$img s$seed $variant rc=$? $(date -Is)"
}

DATASETS="pathmnist dermamnist octmnist bloodmnist breastmnist pneumoniamnist retinamnist tissuemnist organcmnist"

echo "SWEEP_START $(date -Is)"

# ---------- 阶段 A：架构颗粒度（r50 / vit，9 数据集，3 种子）----------
(
  i=0
  for data in $DATASETS; do
    for arch in r50 vit; do
      for seed in 0 1 2; do
        if [ $((i % 2)) -eq 0 ]; then
          run_job "$data" "$arch" 28 "$seed" dense cuda:0
        fi
        i=$((i+1))
      done
    done
  done
  echo "PHASE_A_GPU0_DONE $(date -Is)"
) &

(
  i=0
  for data in $DATASETS; do
    for arch in r50 vit; do
      for seed in 0 1 2; do
        if [ $((i % 2)) -eq 1 ]; then
          run_job "$data" "$arch" 28 "$seed" dense cuda:1
        fi
        i=$((i+1))
      done
    done
  done
  echo "PHASE_A_GPU1_DONE $(date -Is)"
) &

wait

# ---------- 阶段 B：分辨率 × 稀疏（3 数据集）----------
for data in pathmnist octmnist bloodmnist; do
  (
    run_job "$data" r18 64 0 dense cuda:0
    run_job "$data" r18 128 0 dense cuda:0
    run_job "$data" r18 128 0 s24 cuda:0
  ) &
  (
    run_job "$data" r18 64 0 s24 cuda:1
    run_job "$data" r50 64 0 dense cuda:1
    run_job "$data" r50 64 0 s24 cuda:1
  ) &
  wait
done

echo "ALL_DONE $(date -Is)"
ls -1 experiments/sweep/*.json 2>/dev/null | wc -l
