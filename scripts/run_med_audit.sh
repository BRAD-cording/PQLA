#!/usr/bin/env bash
# 跨数据集审计：找"顺序效应"的调节变量
# 预注册：primary family = 9 个 MedMNIST 单标签数据集 × resnet18 × 4b/p0.7，K=9，BH-FDR
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
cd "$HOME/pqqp-overlap" || exit 1
EPOCHS="${EPOCHS:-15}"
DATA=(bloodmnist breastmnist pneumoniamnist retinamnist tissuemnist organamnist)
CFG=()
for d in "${DATA[@]}"; do
  for s in 0 1 2 3 4; do CFG+=("$d $s"); done
done
run_one() {
  local d=$1 s=$2 g=$3
  local tag="${d}_resnet18_s${s}"
  echo "[START] $tag gpu=$g $(date -Is)"
  CUDA_VISIBLE_DEVICES=$g "$PY" -u code/medmnist_order_scan.py \
      --data "$d" --arch resnet18 --seed "$s" --epochs "$EPOCHS" \
      --bits-list "4" --prune-list "0.7" \
      --device cuda:0 --out "experiments/med_audit/${tag}.json" \
      > "experiments/med_audit/${tag}.log" 2>&1
  echo "[END] $tag rc=$? $(date -Is)"
}
mkdir -p experiments/med_audit
for ((i=0; i<${#CFG[@]}; i+=2)); do
  read -r d0 s0 <<< "${CFG[$i]}"; run_one "$d0" "$s0" 0 & p0=$!
  read -r d1 s1 <<< "${CFG[$((i+1))]}"; run_one "$d1" "$s1" 1 & p1=$!
  wait $p0; wait $p1; echo "--- wave $((i/2)) done ---"
done
echo "ALL_DONE $(date -Is)"
