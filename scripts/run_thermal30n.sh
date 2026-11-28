#!/usr/bin/env bash
# 用 train-only 新模型跑真正的 600 s 热稳态（回应可复现性审稿人的 F2）
cd /home/brad/pqqp_edge || exit 1

echo "=== thermal 600s, models30n, pathmnist r18 ==="
python3 orin_e2e.py --mode thermal \
  --onnx models30n/pathmnist_r18_s0_i28_e30_tn_dense.onnx \
  --raw-npz raw/pathmnist_raw.npz --n-classes 9 \
  --precisions fp32,fp16 --sustain 600 \
  --out thermal30n_pathmnist_r18.json 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"
echo THERMAL30N_DONE
