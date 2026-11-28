#!/usr/bin/env bash
# R1.6：对已产出的 _tn 模型批量跑 ONNX Runtime CPU 基线（不占 GPU）
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/ort logs_ort

shopt -s nullglob
for onnx in checkpoints/*_tn_dense.onnx; do
  base=$(basename "$onnx" _dense.onnx)
  # 形如 pathmnist_r18_s0_i28_e30_tn
  data=$(echo "$base" | cut -d_ -f1)
  arch=$(echo "$base" | cut -d_ -f2)
  raw="experiments/deploy/raw_bundle/${data}_raw.npz"
  [ -f "$raw" ] || { echo "[skip] no raw bundle for $data"; continue; }
  case "$data" in
    pathmnist) n=9;; octmnist) n=4;; bloodmnist) n=8;; breastmnist) n=2;;
    *) echo "[skip] no ncls for $data"; continue;;
  esac
  out="experiments/ort/${data}_${arch}_tn.json"
  [ -f "$out" ] && continue
  echo "[ort] $data $arch"
  $PY code/ort_baseline.py --onnx "$onnx" --raw-npz "$raw" --n-classes "$n" \
      --n 100 --out "$out" > "logs_ort/${data}_${arch}.log" 2>&1
  grep -a CPUExecutionProvider "logs_ort/${data}_${arch}.log" | tail -1
done
echo ORT_BATCH_DONE $(date -Is)
