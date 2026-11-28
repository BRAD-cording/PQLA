#!/usr/bin/env bash
# 双卡并行池（可配置）：每行 "data arch seed"，两张卡各跑一个
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
mkdir -p experiments/med
EPOCHS="${EPOCHS:-20}"

CFG=(
  # 补 OCT（ResNet，之前因 3D 灰度崩溃）
  "octmnist resnet18 0"
  "octmnist resnet18 1"
  # ViT：与 LLM 文献同构的架构
  "pathmnist vit 0"
  "pathmnist vit 1"
  "dermamnist vit 0"
  "dermamnist vit 1"
  "octmnist vit 0"
  "octmnist vit 1"
)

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
  read -r d0 a0 s0 <<< "${CFG[$i]}"
  run_one "$d0" "$a0" "$s0" 0 &
  p0=$!
  p1=""
  if (( i+1 < ${#CFG[@]} )); then
    read -r d1 a1 s1 <<< "${CFG[$((i+1))]}"
    run_one "$d1" "$a1" "$s1" 1 &
    p1=$!
  fi
  wait $p0
  [ -n "$p1" ] && wait $p1
  echo "--- wave $((i/2)) done ---"
done
echo "ALL_DONE $(date -Is)"
