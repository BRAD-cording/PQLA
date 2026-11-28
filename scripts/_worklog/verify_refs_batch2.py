"""Second verification batch: corrected EfficientNet DOI, retry 429s with pacing."""
import json
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CANDIDATES = [
    "10.1109/ICCV.2019.00620",        # EfficientNet (ICCV 2019) - corrected candidate
    "10.1007/978-3-031-19775-8_12",   # PTQ4ViT (ECCV 2022)
    "10.1109/CVPRW67362.2025.00308",  # Gafni dual precision
    "10.1109/ICCVW60793.2023.00144",  # Chauhan mixed precision
    "10.1038/s41597-022-01721-8",     # MedMNIST v2
    "10.1016/j.media.2017.07.005",    # Litjens survey
    "10.1109/TNNLS.2022.3201527",     # structured pruning survey
    "10.1016/j.knosys.2020.106622",   # AutoML survey
    "10.1109/ICCV51070.2023.00661",   # RepQ-ViT (ICCV 2023) - candidate
    "10.1016/j.inffus.2023.101886",   # edge AI survey - candidate
]


def fetch(doi):
    url = f"https://api.crossref.org/works/{doi}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "pqqp-audit/1.0 (mailto:research@example.org)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["message"], "OK"
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:50]


for doi in CANDIDATES:
    msg, status = fetch(doi)
    if msg is None:
        print(f"FAIL  {doi}   {status}")
    else:
        title = (msg.get("title") or ["?"])[0][:76]
        year = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
        auth = msg.get("author") or []
        first = auth[0].get("family", "?") if auth else "?"
        print(f"OK    {doi}  {year}  {first}  {title}")
    time.sleep(2.0)   # be polite: Crossref rate limit
