#!/usr/bin/env bash
# 用 train-only 新模型重测端到端（4 数据集，r18）
cd /home/brad/pqqp_edge || exit 1

for cfg in "pathmnist 9" "octmnist 4" "bloodmnist 8" "breastmnist 2"; do
  set -- $cfg
  d=$1; n=$2
  echo "=== e2e $d ==="
  python3 orin_e2e.py --mode e2e \
    --onnx "models30n/${d}_r18_s0_i28_e30_tn_dense.onnx" \
    --raw-npz "raw/${d}_raw.npz" --n-classes "$n" \
    --precisions fp32,fp16 --n 300 \
    --out "e2e30n_${d}_r18.json" 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"
done
echo E2E30N_DONE
