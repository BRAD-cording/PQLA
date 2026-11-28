#!/usr/bin/env bash
# 重训完成后的一键验证流水线（R2.1/R2.2/R2.4/R1.8/R2.6 的收尾）
set -u
cd /home/ubuntu/pqqp-overlap
PY=$HOME/miniforge3/envs/pqqp/bin/python
mkdir -p logs_post experiments/post

echo "WAIT_FOR_RETRAIN $(date -Is)"
for i in $(seq 1 720); do          # 最多等 6 小时
  if grep -q "ALL_DONE" logs30n/queue.log 2>/dev/null; then
    echo "[retrain done] $(date -Is)"
    break
  fi
  sleep 30
done

N=$(ls -1 experiments/sweep30n/*.json 2>/dev/null | wc -l)
echo "[sweep30n files] $N"

# 1) 统计：CI + BH-FDR
echo "== 1. analyze_stats =="
$PY code/analyze_stats.py experiments/sweep30n > experiments/post/stats_sweep30n.md 2>&1
tail -12 experiments/post/stats_sweep30n.md

# 2) 校准去重复核（用新模型）
echo "== 2. calib_refresh (oct) =="
$PY code/calib_refresh.py --data octmnist --arch r18 \
    --out experiments/post/calib_octmnist.json > logs_post/calib_oct.log 2>&1
grep -a "delta" logs_post/calib_oct.log | tail -1

# 3) 延迟重复性（3 次）
echo "== 3. repeat latency =="
bash scripts/run_repeat_latency.sh > logs_post/repeat.log 2>&1
tail -2 logs_post/repeat.log

# 4) batch 扩展至 9 数据集
echo "== 4. batch x 9 datasets =="
bash scripts/run_batch9.sh > logs_post/batch9.log 2>&1
tail -2 logs_post/batch9.log

# 5) 汇总
echo "== 5. summary =="
$PY code/analyze_batcharch.py experiments/batcharch9 > experiments/post/batch9_summary.md 2>&1
tail -14 experiments/post/batch9_summary.md

echo POST_RETRAIN_DONE $(date -Is)
