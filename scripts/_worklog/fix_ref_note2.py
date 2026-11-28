"""按行替换参考文献状态说明（指向核实记录）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
L = io.open(P, encoding="utf-8").read().splitlines()

new = [
    "> Status: all six scholarly references were verified during this writing pass (Crossref registration API /",
    "> arXiv abstract pages, HTTP 200). Per-item fields, and the explicit boundary of what was and was not checked,",
    "> are recorded in `docs/paper/citation-verification.md`. Not yet done: claim-support appropriateness,",
    "> CSL/BibTeX normalization, retraction/correction lookup.",
]

idx = None
for i, l in enumerate(L):
    if l.startswith("> Status:"):
        idx = i
        break
if idx is None:
    raise SystemExit("status line not found")

L[idx:idx + 1] = new
io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("replaced line", idx + 1)
