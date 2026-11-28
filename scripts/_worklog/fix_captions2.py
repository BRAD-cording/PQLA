"""Convert captions to pandoc's native slots, with a non-greedy row pattern and safety checks."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
orig_len = len(s)

# `\|[^\n]*\n` keeps the row pattern on one line; `.*` with DOTALL would swallow the document.
table_re = re.compile(r"\*\*Table (\d+)\.\s*((?:(?!\*\*).)*?)\*\*\s*\n+((?:\|[^\n]*\n)+)", re.S)

matches = list(table_re.finditer(s))
print("table matches:", len(matches))
for m in matches:
    chars = len(m.group(3))
    assert chars < 4000, f"suspiciously large row block for Table {m.group(1)}: {chars}"
    print(f"  Table {m.group(1)}: caption {len(m.group(2))} chars, rows {m.group(3).count(chr(10))}, block {chars} chars")


def fix_table(m):
    num, cap, block = m.group(1), " ".join(m.group(2).split()), m.group(3).rstrip()
    return f"{block}\n\n: **Table {num}.** {cap}\n"


s = table_re.sub(fix_table, s)

fig_re = re.compile(r"!\[[^\]]*\]\((Fig\d+\.pdf)\)\s*\n+\*\*Fig\. (\d)\*\*[ \t]*([^\n]*(?:\n(?!\n)[^\n]*)*)")


def fix_fig(m):
    return f"![**Fig. {m.group(2)}** {' '.join(m.group(3).split())}]({m.group(1)})"


s, n_fig = fig_re.subn(fix_fig, s)
print("figures converted:", n_fig)

assert len(s) > orig_len * 0.9, "content shrank too much"
io.open(P, "w", encoding="utf-8", newline="\n").write(s)

print("remaining bold captions:", len(re.findall(r"\*\*Table \d+\.", s)))
print("pipe rows:", len([l for l in s.splitlines() if l.startswith("|")]))
print("chars:", len(s), "was", orig_len)
