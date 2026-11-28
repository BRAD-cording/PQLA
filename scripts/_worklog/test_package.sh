#!/usr/bin/env bash
# Acceptance test: compile the submission package from an empty directory.
set -u
rm -rf /tmp/pkgtest && mkdir -p /tmp/pkgtest
cd /tmp/pkgtest
tar xzf /tmp/PQLA-submission.tgz
echo "files:"; ls
/home/ubuntu/miniforge3/envs/pqqp/bin/tectonic -X compile main.tex 2>&1 | tail -3
echo "---- result:"
grep -a 'Output written' main.log 2>/dev/null || echo "no log"
ls -la main.pdf 2>/dev/null | awk '{print $5, $9}'
