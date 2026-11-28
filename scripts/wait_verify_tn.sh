#!/usr/bin/env bash
# 等待 train-only 归一化的 ViT 权重产出后，复测 INT8 no-op 是否一致
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/verify logs_verify

CKPT=checkpoints/pathmnist_vit_s0_i28_e30_tn.pt
for i in $(seq 1 300); do
  if [ -f "$CKPT" ]; then
    echo "[found] $CKPT $(date -Is)"
    nice -n 10 $PY code/verify_int8.py --data pathmnist --arch vit \
        --ckpt "$CKPT" --out experiments/verify/noop_tn_pathmnist_vit.json \
        > logs_verify/noop_tn_vit.log 2>&1
    grep -a "判定" logs_verify/noop_tn_vit.log | tail -1

    nice -n 10 $PY code/verify_int8.py --data pathmnist --arch r18 \
        --ckpt checkpoints/pathmnist_r18_s0_i28_e30_tn.pt \
        --out experiments/verify/noop_tn_pathmnist_r18.json \
        > logs_verify/noop_tn_r18.log 2>&1
    grep -a "判定" logs_verify/noop_tn_r18.log | tail -1
    echo "[done] $(date -Is)"
    exit 0
  fi
  sleep 30
done
echo "[timeout] waited 2.5h for $CKPT"
