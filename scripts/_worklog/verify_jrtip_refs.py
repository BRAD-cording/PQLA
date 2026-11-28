"""Verify the JRTIP references proposed by the domain reviewer, via Crossref."""
import json
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOIS = [
    "10.1007/s11554-025-01703-0",
    "10.1007/s11554-026-01889-x",
    "10.1007/s11554-025-01670-6",
    "10.1007/s11554-024-01420-0",
    "10.1007/s11554-016-0568-0",
]

for doi in DOIS:
    req = urllib.request.Request(f"https://api.crossref.org/works/{doi}",
                                 headers={"User-Agent": "pqqp-audit/1.0 (mailto:research@example.org)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            m = json.load(r)["message"]
        title = (m.get("title") or ["?"])[0][:88]
        year = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        cont = (m.get("container-title") or ["?"])[0][:40]
        vol = m.get("volume", "?")
        page = m.get("page", "?")
        auth = m.get("author") or [{}]
        first = auth[0].get("family", "?")
        print(f"OK   {doi}\n     {first} et al. {year} | {cont} vol {vol} p {page}\n     {title}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {doi}  {str(exc)[:60]}")
    time.sleep(8.0)
