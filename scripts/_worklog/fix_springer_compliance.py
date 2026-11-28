"""Springer compliance fixes, second attempt: placeholder-safe table renumbering."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# ---------- 1) tables: two-pass with unique placeholders ----------
caps, order = re.findall(r"\*\*Table ([0-9]+[a-z]?)\.", s), []
for c in caps:
    if c not in order:
        order.append(c)
mapping = {old: str(i + 1) for i, old in enumerate(order)}

# pass A: every reference -> unique token (longest key first: "Table 2" must not eat "Table 2d")
for old in sorted(order, key=len, reverse=True):
    s = s.replace(f"Table {old}", f"@@T{old}@@")
# pass B: token -> final number
for old, new in mapping.items():
    s = s.replace(f"@@T{old}@@", f"Table {new}")
print("tables:", dict(zip(order, mapping.values())))

# ---------- 2) figure captions ----------
def cap(m):
    return f"**Fig. {m.group(1)}** " + m.group(2).strip().rstrip(".")


s = re.sub(r"\*\*Figure (\d+)\.\s*([^*]+)\*\*", cap, s)
s = re.sub(r"\bFigure (\d)\b", r"Fig. \1", s)

# ---------- 3) heading ----------
s = s.replace("## Declarations", "## Statements and Declarations")

# ---------- 4) abstract abbreviations ----------
s = s.replace("under an explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors",
              "under an explicit quantize-then-dequantize (Q/DQ) graph quantizes to 206 INT8 tensors", 1)
s = s.replace("lie within one percentage point under TOST",
              "lie within one percentage point under a two one-sided test (TOST)", 1)

# ---------- 5) data availability ----------
s = re.sub(r"a release archive containing the harness and\s+all raw measurement files is prepared for publication "
           r"and will be deposited upon acceptance\.",
           "the harness, the raw measurement files and the manuscript sources are publicly available at "
           "https://github.com/BRAD-cording/PQLA, and a release archive will be deposited with a DOI upon "
           "acceptance.", s, count=1)

# ---------- 6) flatten figure paths ----------
s = re.sub(r"\]\(figures/([^)]+)\)", r"](\1)", s)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

print("tables now :", re.findall(r"\*\*Table (\d+)\.", s))
print("captions   :", re.findall(r"\*\*Fig\. (\d)\*\*", s))
print("heading    :", [l for l in s.splitlines() if l.startswith("## ") and "eclar" in l])
print("fig paths  :", sorted(set(re.findall(r"\]\(([a-z0-9_]+\.png)\)", s))))
print("repo cited :", "BRAD-cording/PQLA" in s)
