"""Move table/figure captions into pandoc's native caption slots.

Before: a bold "**Table N. ...**" paragraph followed by a pipe table -> the caption stayed in the text flow and
the table floated away on its own page.
After:  the table carries `: **Table N.** ...` and the figure carries its caption as alt text, so pandoc emits a
real \\caption inside the float.
"""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# ---------------- tables ----------------
table_re = re.compile(
    r"\*\*Table (\d+)\.\s*(.*?)\*\*\s*\n+((?:\|.*\n)+)", re.S)


def fix_table(m):
    num, cap, block = m.group(1), " ".join(m.group(2).split()), m.group(3).rstrip()
    return f"{block}\n\n: **Table {num}.** {cap}\n"


s, n_tab = table_re.subn(fix_table, s)
print("tables converted:", n_tab)

# ---------------- figures ----------------
fig_re = re.compile(
    r"!\[[^\]]*\]\((Fig\d+\.pdf)\)\s*\n+\*\*Fig\. (\d)\*\*[ \t]*([^\n]*(?:\n(?!\n)[^\n]*)*)")


def fix_fig(m):
    path, num, cap = m.group(1), m.group(2), " ".join(m.group(3).split())
    return f"![**Fig. {num}** {cap}]({path})"


s, n_fig = fig_re.subn(fix_fig, s)
print("figures converted:", n_fig)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

print("leftover bold captions:",
      len(re.findall(r"\*\*Table \d+\.", s)), len(re.findall(r"\*\*Fig\. \d\*\*", s)))
