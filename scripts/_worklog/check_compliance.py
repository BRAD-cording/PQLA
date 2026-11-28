"""Check JRTIP hard requirements: abstract 150-250 words, 4-6 keywords."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

m = re.search(r"## Abstract\s*(.*?)\n---", s, re.S)
abs_txt = m.group(1)
kw_match = re.search(r"\*\*Keywords\*\*:(.*)$", abs_txt, re.S)
kw = kw_match.group(1).strip().rstrip(".")
body = abs_txt[:kw_match.start()]

words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", body)
print(f"abstract words: {len(words)}   (JRTIP requires 150-250)")

items = [k.strip() for k in kw.split(";") if k.strip()]
print(f"keywords: {len(items)}   (JRTIP requires 4-6)")
for i in items:
    print("   -", i)
