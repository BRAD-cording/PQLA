"""Renumber tables consecutively by order of appearance (placeholder-safe, longest key first)."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

order = []
for c in re.findall(r"\*\*Table ([0-9]+[a-z]?)\.", s):
    if c not in order:
        order.append(c)
mapping = {old: str(i + 1) for i, old in enumerate(order)}
print("order:", order, "->", [mapping[o] for o in order])

for old in sorted(order, key=len, reverse=True):
    s = s.replace(f"Table {old}", f"@@T{old}@@")
for old, new in mapping.items():
    s = s.replace(f"@@T{old}@@", f"Table {new}")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("now:", re.findall(r"\*\*Table (\d+)\.", s))
