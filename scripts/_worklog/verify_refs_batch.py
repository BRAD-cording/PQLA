"""Batch-verify candidate reference DOIs against Crossref (free, no key).

Prints a compact table: DOI -> CONFIRMED (title/year) or FAILED.
Only CONFIRMED entries may enter the reference list.
"""
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CANDIDATES = [
    # quantization foundations
    "10.1109/CVPR.2018.00286",   # Jacob et al., integer-arithmetic-only inference
    "10.1109/CVPR.2016.90",      # He et al., ResNet
    "10.1109/ICCV48922.2021.00986",  # Liu et al., Swin
    "10.1109/CVPR.2018.00474",   # Sandler et al., MobileNetV2
    "10.1109/CVPR.2019.00453",   # Tan & Le, EfficientNet
    # PTQ for ViT / mixed precision
    "10.1007/s43684-025-00121-0",    # H-ViT
    "10.1109/CVPRW67362.2025.00308",  # Gafni et al., dual precision
    "10.1109/TMC.2025.3582583",      # NestQuant
    "10.1109/ICCVW60793.2023.00144",  # Chauhan et al., mixed precision PTQ
    # data / domain
    "10.1038/s41597-022-01721-8",     # MedMNIST v2
    "10.1016/j.media.2017.07.005",    # Litjens et al., survey on deep learning in MIA
    "10.1146/annurev-bioeng-071516-044442",  # Shen et al., deep learning in MIA
    # edge / deployment
    "10.1109/ACCESS.2026.3712902",    # Szegedi et al., Orin Nano comparison
    "10.1016/j.future.2024.107654",   # VLCQ
    # compression / pruning
    "10.1109/TNNLS.2022.3201527",     # structured pruning survey (candidate)
    "10.1109/TPAMI.2022.3152247",     # Han et al., survey on vision transformer
    # AutoML / efficiency
    "10.1016/j.knosys.2020.106622",   # AutoML survey (candidate)
]


def fetch(doi):
    url = f"https://api.crossref.org/works/{doi}"
    req = urllib.request.Request(url, headers={"User-Agent": "pqqp-audit/1.0 (mailto:none@example.org)"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.load(r)["message"], r.status
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:60]


ok, bad = [], []
for doi in CANDIDATES:
    msg, status = fetch(doi)
    if msg is None:
        bad.append((doi, status))
        print(f"FAIL  {doi}   {status}")
        continue
    title = (msg.get("title") or ["?"])[0][:78]
    year = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
    auth = msg.get("author") or []
    first = auth[0].get("family", "?") if auth else "?"
    ok.append(doi)
    print(f"OK    {doi}  {year}  {first}  {title}")

print(f"\nconfirmed {len(ok)}/{len(CANDIDATES)}")
