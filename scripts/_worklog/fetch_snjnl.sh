#!/usr/bin/env bash
# Fetch the Springer Nature LaTeX template bundle (sn-jnl).
set -u
cd /tmp
rm -rf snjnl
mkdir -p snjnl
cd snjnl

URLS=(
  "https://resource-cms.springernature.com/springer-cms/rest/v1/content/19238648/data/v6"
  "https://media.springernature.com/full/springer-cms/rest/v1/content/19238648/data/v6"
  "https://resource-cms.springernature.com/springer-cms/rest/v1/content/19238648/data/v5"
)

for u in "${URLS[@]}"; do
  echo "try: $u"
  if curl -sL --max-time 90 "$u" -o sn.zip; then
    size=$(stat -c%s sn.zip 2>/dev/null || echo 0)
    echo "  size=$size"
    if [ "$size" -gt 20000 ]; then
      file sn.zip
      unzip -o -q sn.zip && echo "unzipped OK" && ls
      exit 0
    fi
  fi
done
echo "ALL FAILED"
