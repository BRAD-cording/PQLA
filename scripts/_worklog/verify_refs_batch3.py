"""Verify 10 additional references (arXiv API + Crossref with pacing)."""
import json
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ARXIV = ["2102.04010", "2406.17749", "2409.16808", "2307.16834"]
DOIS = [
    "10.1145/3583740.3628442",
    "10.1145/3613424.3614312",
    "10.1109/HPEC55821.2022.9926300",
    "10.1145/3804601.3804742",
    "10.1007/978-3-031-53963-3_25",
    "10.1109/ACCESS.2022.3214214",
]

# --- arXiv batch ---
url = "http://export.arxiv.org/api/query?id_list=" + ",".join(ARXIV) + "&max_results=10"
with urllib.request.urlopen(url, timeout=60) as r:
    xml = r.read().decode("utf-8")
ns = {"a": "http://www.w3.org/2005/Atom"}
found = {}
for e in ET.fromstring(xml).findall("a:entry", ns):
    eid = e.find("a:id", ns).text.rsplit("/", 1)[-1].split("v")[0]
    found[eid] = (" ".join(e.find("a:title", ns).text.split()),
                  e.findall("a:author", ns)[0].find("a:name", ns).text,
                  e.find("a:published", ns).text[:4])
for i in ARXIV:
    print(f"{'OK  ' if i in found else 'MISS'}  arXiv:{i}  " +
          (f"{found[i][2]}  {found[i][1]}  {found[i][0][:64]}" if i in found else ""))

print()
# --- Crossref with pacing ---
for doi in DOIS:
    req = urllib.request.Request(f"https://api.crossref.org/works/{doi}",
                                 headers={"User-Agent": "pqqp-audit/1.0 (mailto:research@example.org)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            m = json.load(r)["message"]
        t = (m.get("title") or ["?"])[0][:64]
        y = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        a = (m.get("author") or [{}])[0].get("family", "?")
        print(f"OK    {doi}  {y}  {a}  {t}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  {doi}  {str(exc)[:40]}")
    time.sleep(3.0)
