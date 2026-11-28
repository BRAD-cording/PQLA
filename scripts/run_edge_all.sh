#!/usr/bin/env bash
# 在 Orin 上跑 4 个代表性数据集的部署测量（FP32 / FP16）
cd /home/brad/pqqp_edge || exit 1

run_one() {
  d=$1
  n=$2
  echo "=== $d (ncls=$n) ==="
  python3 orin_measure.py \
    --onnx "models/${d}_resnet18_s0.onnx" \
    --test-npz "bundle/${d}_test.npz" \
    --val-npz "bundle/${d}_val.npz" \
    --n-classes "$n" \
    --out "edge_${d}.json" \
    --precisions fp32,fp16 \
    --iters 200 \
    --sustain-sec 30 \
    --workspace-mb 256 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"
}

run_one pathmnist 9
run_one octmnist 4
run_one bloodmnist 8
run_one breastmnist 2

echo EDGE_ALL_DONE
