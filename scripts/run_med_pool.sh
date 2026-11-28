#!/usr/bin/env bash
# 双 4090 并行池：每波两张卡各跑一个 config，波内 wait
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
mkdir -p experiments/med

EPOCHS="${EPOCHS:-10}"
ARCH="${ARCH:-resnet18}"

# 6 个 config：3 数据集 × 2 种子
CFG=(
  "pathmnist 0" "dermamnist 0"
  "octmnist 0"  "pathmnist 1"
  "dermamnist 1" "octmnist 1"
)

run_one() {  # $1=data $2=seed $3=gpu
  local d=$1 s=$2 g=$3
  local tag="${d}_${ARCH}_s${s}"
  echo "[START] $tag gpu=$g $(date -Is)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u code/medmnist_order_scan.py \
      --data "$d" --arch "$ARCH" --seed "$s" --epochs "$EPOCHS" \
      --device cuda:0 --out "experiments/med/${tag}.json" \
      > "experiments/med/${tag}.log" 2>&1
  echo "[END] $tag rc=$? $(date -Is)"
}

for ((i=0; i<${#CFG[@]}; i+=2)); do
  read -r d0 s0 <<< "${CFG[$i]}"
  run_one "$d0" "$s0" 0 &
  p0=$!
  if (( i+1 < ${#CFG[@]} )); then
    read -r d1 s1 <<< "${CFG[$((i+1))]}"
    run_one "$d1" "$s1" 1 &
    p1=$!
  else
    p1=""
  fi
  wait $p0
  [ -n "$p1" ] && wait $p1
  echo "--- wave $((i/2)) done ---"
done

echo "ALL_DONE $(date -Is)"
