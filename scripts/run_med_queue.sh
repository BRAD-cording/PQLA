#!/usr/bin/env bash
# 动态双卡队列：谁空谁接，跳过已完成 JSON。任务行：data arch seed bits prune outdir
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
EPOCHS="${EPOCHS:-15}"

# 任务表
TASKS=()
# A. OCT 加固：把唯一复现的效应做到 n=10（种子 10..14）
for s in 10 11 12 13 14; do TASKS+=("octmnist resnet18 $s 4 0.7 med_audit"); done
# B. 架构调节：ViT 在三个关键数据集上（种子 5..9）
for s in 5 6 7 8 9; do
  TASKS+=("octmnist vit $s 4 0.7 med_audit")
  TASKS+=("pathmnist vit $s 4 0.7 med_audit")
  TASKS+=("dermamnist vit $s 4 0.7 med_audit")
done
# C. 更多数据集（种子 0..4）
for s in 0 1 2 3 4; do
  TASKS+=("organcmnist resnet18 $s 4 0.7 med_audit")
  TASKS+=("organsmnist resnet18 $s 4 0.7 med_audit")
done

declare -A SLOT_PID=([0]="" [1]="")
launch() {  # $1=task $2=gpu
  local d a s b p o
  read -r d a s b p o <<< "$1"
  local tag="${d}_${a}_s${s}"
  mkdir -p "experiments/$o"
  echo "[START] $tag gpu=$2 $(date -Is)"
  CUDA_VISIBLE_DEVICES=$2 "$PY" -u code/medmnist_order_scan.py \
      --data "$d" --arch "$a" --seed "$s" --epochs "$EPOCHS" \
      --bits-list "$b" --prune-list "$p" \
      --device cuda:0 --out "experiments/$o/${tag}.json" \
      > "experiments/$o/${tag}.log" 2>&1 &
  SLOT_PID[$2]=$!
}

queue=()
for t in "${TASKS[@]}"; do
  read -r d a s b p o <<< "$t"
  tag="${d}_${a}_s${s}"
  [ -f "experiments/$o/${tag}.json" ] && continue
  queue+=("$t")
done
echo "QUEUE=${#queue[@]} tasks"

while :; do
  running=0; freed=""
  for g in 0 1; do
    pid="${SLOT_PID[$g]}"
    if [ -n "$pid" ]; then
      if kill -0 "$pid" 2>/dev/null; then running=$((running+1)); else freed="$g"; SLOT_PID[$g]=""; echo "[FREE] gpu=$g $(date -Is)"; fi
    else
      freed="$g"
    fi
  done
  while [ -n "$freed" ] && [ ${#queue[@]} -gt 0 ]; do
    g="${freed:0:1}"; freed="${freed:1}"
    t="${queue[0]}"; queue=("${queue[@]:1}")
    launch "$t" "$g"
  done
  [ ${#queue[@]} -eq 0 ] && [ -z "${SLOT_PID[0]}${SLOT_PID[1]}" ] && break
  sleep 5
done
echo "ALL_DONE $(date -Is)"
