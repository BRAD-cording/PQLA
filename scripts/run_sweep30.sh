#!/usr/bin/env bash
# 收敛版扫描：epochs=30，三架构 × 9 数据集 × 3 种子，双卡并行
set -u
cd /home/ubuntu/pqqp-overlap

PY=$HOME/miniforge3/envs/pqqp/bin/python
EPOCHS=30
mkdir -p experiments/sweep30 logs30 checkpoints

run_job() {
  data=$1; arch=$2; img=$3; seed=$4; variant=$5; dev=$6
  out="experiments/sweep30/${data}_${arch}_i${img}_s${seed}_e${EPOCHS}_${variant}.json"
  if [ -f "$out" ]; then
    echo "[skip] $out"
    return 0
  fi
  echo "[start] $data $arch i$img s$seed $variant on $dev $(date -Is)"
  $PY code/deploy_sweep.py --data "$data" --arch "$arch" --img "$img" --seed "$seed" \
      --variant "$variant" --epochs "$EPOCHS" --precisions fp32,fp16,int8 \
      --bench-iters 300 --device "$dev" --out "$out" \
      > "logs30/${data}_${arch}_i${img}_s${seed}_${variant}.log" 2>&1
  echo "[done] $data $arch i$img s$seed $variant rc=$? $(date -Is)"
}

DATASETS="pathmnist dermamnist octmnist bloodmnist breastmnist pneumoniamnist retinamnist tissuemnist organcmnist"

echo "SWEEP30_START $(date -Is)"

# 81 个 dense 任务，按奇偶分给两张卡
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
  echo "PHASE_A_GPU0_DONE $(date -Is)"
) &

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
  echo "PHASE_A_GPU1_DONE $(date -Is)"
) &

wait

# 9 个 2:4 任务（收敛模型上重做稀疏，排除欠训练的干扰）
(
  run_job pathmnist r18 28 0 s24 cuda:0
  run_job octmnist r18 28 0 s24 cuda:0
  run_job bloodmnist r18 28 0 s24 cuda:0
  run_job pathmnist r50 28 0 s24 cuda:0
  run_job octmnist r50 28 0 s24 cuda:0
) &
(
  run_job bloodmnist r50 28 0 s24 cuda:1
  run_job pathmnist vit 28 0 s24 cuda:1
  run_job octmnist vit 28 0 s24 cuda:1
  run_job bloodmnist vit 28 0 s24 cuda:1
) &
wait

echo "ALL_DONE $(date -Is)"
ls -1 experiments/sweep30/*.json 2>/dev/null | wc -l
