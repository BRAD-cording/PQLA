#!/usr/bin/env bash
# Fetch sn-jnl (Springer Nature LaTeX class) from CTAN mirrors.
set -u
cd /tmp
rm -rf snjnl
mkdir -p snjnl
cd snjnl

MIRRORS=(
  "https://mirrors.ctan.org/macros/latex/contrib/sn-jnl.zip"
  "https://mirror.ctan.org/macros/latex/contrib/sn-jnl.zip"
  "https://ftp.fau.de/ctan/macros/latex/contrib/sn-jnl.zip"
  "https://ctan.org/pkg/sn-jnl"
)

for u in "${MIRRORS[@]}"; do
  echo "try: $u"
  curl -sL --max-time 90 "$u" -o sn.zip || continue
  size=$(stat -c%s sn.zip 2>/dev/null || echo 0)
  echo "  size=$size"
  if [ "$size" -gt 50000 ]; then
    unzip -o -q sn.zip && echo "UNZIPPED" && ls -1 && exit 0
  fi
done
echo "ALL FAILED"
