#!/usr/bin/env bash
# 等待 OCT 的 _tn 权重产出后，自动量化校准集污染的影响（R1.8）
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p experiments/calib logs_calib

CKPT=checkpoints/octmnist_r18_s0_i28_e30_tn.pt
for i in $(seq 1 240); do
  if [ -f "$CKPT" ]; then
    echo "[found] $CKPT at $(date -Is)"
    $PY code/calib_refresh.py --data octmnist --arch r18 --out experiments/calib/octmnist_r18.json \
        > logs_calib/octmnist_r18.log 2>&1
    echo "[done] calib_refresh oct rc=$?"
    exit 0
  fi
  sleep 30
done
echo "[timeout] waited 2h for $CKPT"
