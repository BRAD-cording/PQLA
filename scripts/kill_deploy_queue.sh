#!/usr/bin/env bash
# 精确清理部署队列：杀父脚本 + 所有 deploy_measure，排除当前 shell 自身
MY=$$
for p in $(pgrep -f run_deploy_queue.sh 2>/dev/null); do
  if [ "$p" != "$MY" ]; then
    kill -9 "$p" 2>/dev/null
  fi
done
pkill -9 -f "code/deploy_measure.py" 2>/dev/null
sleep 2
echo "--- remaining deploy_measure ---"
pgrep -fa "code/deploy_measure.py" || echo "none"
echo "--- remaining queue ---"
pgrep -fa "run_deploy_queue.sh" || echo "none"
