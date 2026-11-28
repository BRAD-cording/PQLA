#!/usr/bin/env bash
# 补跑 OCT（ResNet + ViT），双卡并行
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
EPOCHS="${EPOCHS:-20}"
CFG=("octmnist resnet18 0" "octmnist resnet18 1" "octmnist vit 0" "octmnist vit 1")
run_one() {
  local d=$1 a=$2 s=$3 g=$4
  local tag="${d}_${a}_s${s}"
  echo "[START] $tag gpu=$g $(date -Is)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u code/medmnist_order_scan.py \
      --data "$d" --arch "$a" --seed "$s" --epochs "$EPOCHS" \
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
