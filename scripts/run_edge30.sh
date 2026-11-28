#!/usr/bin/env bash
# Orin 收敛模型重测：4 数据集 × {r18, vit} × {FP32, FP16}
cd /home/brad/pqqp_edge || exit 1

run_one() {
  d=$1
  n=$2
  a=$3
  echo "=== $d / $a (ncls=$n) ==="
  python3 orin_measure.py \
    --onnx "models30/${d}_${a}_s0_i28_e30_dense.onnx" \
    --test-npz "bundle/${d}_test.npz" \
    --val-npz "bundle/${d}_val.npz" \
    --n-classes "$n" \
    --out "edge30_${d}_${a}.json" \
    --precisions fp32,fp16 \
    --iters 200 \
    --sustain-sec 30 \
    --workspace-mb 256 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"
}

for a in r18 vit; do
  run_one pathmnist 9 "$a"
  run_one octmnist 4 "$a"
  run_one bloodmnist 8 "$a"
  run_one breastmnist 2 "$a"
done

echo EDGE30_DONE
