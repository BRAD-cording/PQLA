"""Add the corresponding author's ORCID and bring keywords back within the 4-6 limit."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
ORCID = "0009-0001-3994-7627"

# 1) author line: attach the ORCID to the corresponding author
old_auth = "**Yibo Zhang** (corresponding author)"
if ORCID not in s:
    s = s.replace(old_auth, f"**Yibo Zhang** (corresponding author, ORCID {ORCID})", 1)
    print("ORCID added to the author line")

# 2) keywords back to 6
s = s.replace("medical image classification; real-time inference; deployment audit",
              "medical image classification; real-time inference", 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

kw = re.search(r"\*\*Keywords\*\*:(.*)$", s, re.S).group(1).strip().splitlines()[0]
print("keywords:", [k.strip() for k in kw.split(";") if k.strip()], f"({len([k for k in kw.split(';') if k.strip()])})")
print("author line:", [l for l in s.splitlines() if "Yibo Zhang" in l][:1])
