#!/usr/bin/env bash
# R1.6：ONNX Runtime CUDA 基线（需把 cuDNN/cuBLAS 挂到 LD_LIBRARY_PATH）
set -u
cd /home/ubuntu/pqqp-overlap
SP=$HOME/miniforge3/envs/pqqp/lib/python3.9/site-packages/nvidia
export LD_LIBRARY_PATH="$SP/cudnn/lib:$SP/cublas/lib:${LD_LIBRARY_PATH:-}"
PY=$HOME/miniforge3/envs/pqqp/bin/python

mkdir -p experiments/ort

for cfg in "pathmnist 9" "octmnist 4" "bloodmnist 8"; do
  set -- $cfg
  data=$1; n=$2
  echo "=== ORT $data ==="
  $PY code/ort_baseline.py \
    --onnx "checkpoints/${data}_r18_s0_i28_e30_tn_dense.onnx" \
    --raw-npz "experiments/deploy/raw_bundle/${data}_raw.npz" \
    --n-classes "$n" --n 200 \
    --out "experiments/ort/${data}_r18.json" 2>&1 | grep -v -i "warn\|^\s*$" | tail -4
done

echo "=== TensorRT 对照（同模型）==="
$PY code/trt_qdq_4090.py --help >/dev/null 2>&1 || true
echo ORT_DONE $(date -Is)
