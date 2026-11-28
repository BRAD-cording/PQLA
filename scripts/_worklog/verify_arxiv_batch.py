"""Verify arXiv identifiers in one batch via the arXiv API (free, compact)."""
import sys
import urllib.request
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IDS = [
    "2012.12877",  # DeiT (Touvron et al.)
    "1510.00149",  # Deep Compression (Han et al.)
    "1803.03635",  # Lottery Ticket Hypothesis (Frankle & Carbin)
    "2103.13630",  # Gholami et al., survey of quantization methods
    "1806.08342",  # Krishnamoorthi, quantizing deep conv nets
    "2106.08295",  # Nagel et al., white paper on neural network quantization
    "2111.12293",  # PTQ4ViT (Yuan et al., arXiv version)
    "2305.10548",  # RepQ-ViT candidate
    "2302.07982",  # I-ViT candidate
    "2203.05740",  # QDrop (Wei et al.)
]

url = ("http://export.arxiv.org/api/query?id_list=" + ",".join(IDS)
       + "&max_results=20")
with urllib.request.urlopen(url, timeout=60) as r:
    xml = r.read().decode("utf-8")

ns = {"a": "http://www.w3.org/2005/Atom"}
root = ET.fromstring(xml)
found = {}
for entry in root.findall("a:entry", ns):
    eid = entry.find("a:id", ns).text.rsplit("/", 1)[-1]
    title = " ".join(entry.find("a:title", ns).text.split())
    authors = entry.findall("a:author", ns)
    first = authors[0].find("a:name", ns).text if authors else "?"
    year = entry.find("a:published", ns).text[:4]
    found[eid.split("v")[0]] = (title, first, year)

for i in IDS:
    if i in found:
        t, a, y = found[i]
        print(f"OK    {i}  {y}  {a}  {t[:72]}")
    else:
        print(f"MISS  {i}")
