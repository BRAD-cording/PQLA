#!/usr/bin/env bash
# Assemble the submission package (source + artwork + class files + supplement).
set -eu
cd /home/ubuntu/pqqp-overlap/docs/paper
rm -rf submission && mkdir -p submission

cp paper_svjour3.tex submission/main.tex
for n in 1 2 3; do
  cp "Fig$n.eps" submission/
  cp "Fig$n.pdf" submission/
done
cp svjour3.cls svglov3.clo submission/ 2>/dev/null || true
cp ESM_1.pdf submission/

ls -la submission | awk 'NR>1 {print $5, $9}'
echo "---- total:"
du -sh submission
echo "---- tar:"
cd submission && tar czf /tmp/PQLA-submission.tgz . && ls -la /tmp/PQLA-submission.tgz | awk '{print $5}'
