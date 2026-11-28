#!/usr/bin/env bash
# INT8 no-op 检测：3 架构 x 3 数据集，判断 INT8 是否真的生效
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/verify logs_verify

for data in pathmnist octmnist bloodmnist; do
  for arch in r18 r50 vit; do
    ckpt="checkpoints/${data}_${arch}_s0_i28_e30.pt"
    out="experiments/verify/noop_${data}_${arch}.json"
    [ -f "$out" ] && continue
    [ -f "$ckpt" ] || { echo "[skip] $ckpt missing"; continue; }
    echo "[start] $data $arch"
    nice -n 10 $PY code/verify_int8.py --data "$data" --arch "$arch" --ckpt "$ckpt" --out "$out" \
        > "logs_verify/${data}_${arch}.log" 2>&1
    grep -a "INT8 生效" "logs_verify/${data}_${arch}.log" | tail -1
  done
done
echo VERIFY_DONE $(date -Is)
