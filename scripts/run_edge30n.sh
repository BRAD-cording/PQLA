#!/usr/bin/env bash
# N4：用 train-only 归一化的新模型重测边缘（4 数据集 × 2 架构）
cd /home/brad/pqqp_edge || exit 1

run_one() {
  d=$1; n=$2; a=$3
  echo "=== $d / $a (ncls=$n) ==="
  python3 orin_measure.py \
    --onnx "models30n/${d}_${a}_s0_i28_e30_tn_dense.onnx" \
    --test-npz "bundle30n/${d}_test.npz" \
    --val-npz "bundle30n/${d}_val.npz" \
    --n-classes "$n" \
    --out "edge30n_${d}_${a}.json" \
    --precisions fp32,fp16 \
    --iters 200 --sustain-sec 30 --workspace-mb 256 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"
}

for a in r18 vit; do
  run_one pathmnist 9 "$a"
  run_one octmnist 4 "$a"
  run_one bloodmnist 8 "$a"
  run_one breastmnist 2 "$a"
done

echo EDGE30N_DONE
