#!/usr/bin/env bash
# Verify the proposed JRTIP DOIs through doi.org content negotiation (compact CSL JSON).
set -u
DOIS=(
  "10.1007/s11554-025-01703-0"
  "10.1007/s11554-026-01889-x"
  "10.1007/s11554-025-01670-6"
  "10.1007/s11554-024-01420-0"
)
for d in "${DOIS[@]}"; do
  echo "=== $d"
  curl -sL --max-time 40 -H "Accept: application/vnd.citationstyles.csl+json" "https://doi.org/$d" \
    | python3 -c 'import json,sys
try:
    m=json.load(sys.stdin)
    a=m.get("author",[{}])[0].get("family","?")
    print("  OK |", a, m.get("issued",{}).get("date-parts",[[None]])[0][0], "|",
          (m.get("container-title") or "?")[:38], "| vol", m.get("volume","?"), "| p", m.get("page","?"))
    print("  title:", (m.get("title") or "?")[:96])
except Exception as e:
    print("  FAIL", str(e)[:70])'
  sleep 2
done
