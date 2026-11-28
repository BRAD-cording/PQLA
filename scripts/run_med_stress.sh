#!/usr/bin/env bash
# 压力测试：b in {2,4,8} x p in {0.3,0.5,0.7}，3 数据集 x 2 架构 x 2 种子
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
EPOCHS="${EPOCHS:-20}"
BITS="${BITS:-2,4,8}"
PRUNES="${PRUNES:-0.3,0.5,0.7}"
CFG=(
  "pathmnist resnet18 0" "dermamnist resnet18 0"
  "octmnist resnet18 0"  "pathmnist vit 0"
  "dermamnist vit 0"     "octmnist vit 0"
  "pathmnist resnet18 1" "dermamnist resnet18 1"
  "octmnist resnet18 1"  "pathmnist vit 1"
  "dermamnist vit 1"     "octmnist vit 1"
)
run_one() {
  local d=$1 a=$2 s=$3 g=$4
  local tag="${d}_${a}_s${s}"
  echo "[START] $tag gpu=$g $(date -Is)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u code/medmnist_order_scan.py \
      --data "$d" --arch "$a" --seed "$s" --epochs "$EPOCHS" \
      --bits-list "$BITS" --prune-list "$PRUNES" \
      --device cuda:0 --out "experiments/med/${tag}.json" \
      > "experiments/med/${tag}.log" 2>&1
  echo "[END] $tag rc=$? $(date -Is)"
}
for ((i=0; i<${#CFG[@]}; i+=2)); do
  read -r d0 a0 s0 <<< "${CFG[$i]}"; run_one "$d0" "$a0" "$s0" 0 & p0=$!
  read -r d1 a1 s1 <<< "${CFG[$((i+1))]}"; run_one "$d1" "$a1" "$s1" 1 & p1=$!
  wait $p0; wait $p1; echo "--- wave $((i/2)) done ---"
done
echo "ALL_DONE $(date -Is)"
