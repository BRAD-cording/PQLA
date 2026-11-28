#!/usr/bin/env bash
# Orin 端到端测量 + 10 分钟热稳态
cd /home/brad/pqqp_edge || exit 1

run_e2e() {
  d=$1
  n=$2
  echo "=== e2e $d ==="
  python3 orin_e2e.py --mode e2e \
    --onnx "models30/${d}_r18_s0_i28_e30_dense.onnx" \
    --raw-npz "raw/${d}_raw.npz" --n-classes "$n" \
    --precisions fp32,fp16 --n 300 \
    --out "e2e_${d}_r18.json" 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"
}

run_e2e pathmnist 9
run_e2e octmnist 4
run_e2e bloodmnist 8
run_e2e breastmnist 2

echo "=== thermal 600s pathmnist r18 ==="
python3 orin_e2e.py --mode thermal \
  --onnx models30/pathmnist_r18_s0_i28_e30_dense.onnx \
  --raw-npz raw/pathmnist_raw.npz --n-classes 9 \
  --precisions fp32,fp16 --sustain-sec 600 \
  --out thermal_pathmnist_r18.json 2>&1 | grep -v -i "deprecat\|NvMap\|TRT\] \[W\]"

echo E2E_ALL_DONE
