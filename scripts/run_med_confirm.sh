#!/usr/bin/env bash
# 确证实验（预注册）：3 cell × 5 新种子（5..9）
# 预注册：primary family = {pathmnist, octmnist, dermamnist} × resnet18 × 4b/p0.7
# 校正：BH-FDR over K=3；α=0.05；n=5 个独立训练种子（种子=算法重复，非样本量）
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
EPOCHS="${EPOCHS:-20}"
CFG=()
for s in 5 6 7 8 9; do
  CFG+=("pathmnist resnet18 $s" "octmnist resnet18 $s" "dermamnist resnet18 $s")
done
run_one() {
  local d=$1 a=$2 s=$3 g=$4
  local tag="${d}_${a}_s${s}"
  echo "[START] $tag gpu=$g $(date -Is)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u code/medmnist_order_scan.py \
      --data "$d" --arch "$a" --seed "$s" --epochs "$EPOCHS" \
      --bits-list "4" --prune-list "0.7" \
      --device cuda:0 --out "experiments/med_conf/${tag}.json" \
      > "experiments/med_conf/${tag}.log" 2>&1
  echo "[END] $tag rc=$? $(date -Is)"
}
mkdir -p experiments/med_conf
for ((i=0; i<${#CFG[@]}; i+=2)); do
  read -r d0 a0 s0 <<< "${CFG[$i]}"; run_one "$d0" "$a0" "$s0" 0 & p0=$!
  read -r d1 a1 s1 <<< "${CFG[$((i+1))]}"; run_one "$d1" "$a1" "$s1" 1 & p1=$!
  wait $p0; wait $p1; echo "--- wave $((i/2)) done ---"
done
echo "ALL_DONE $(date -Is)"
