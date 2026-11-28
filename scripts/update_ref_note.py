"""更新参考文献状态说明，指向核实记录文件。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old = ("> Status: `[V]` = metadata verified via Crossref / arXiv during this writing pass; "
       "`[unverified]` = not yet independently verified and must be resolved before submission.")
new = ("> Status: all six scholarly references were verified during this writing pass "
       "(Crossref registration API / arXiv abstract pages, HTTP 200). Per-item fields and the explicit\n"
       "> boundary of what was and was not checked are recorded in `docs/paper/citation-verification.md`. "
       "Not yet done: claim-support appropriateness,\n"
       "> CSL/BibTeX field normalization, and retraction/correction lookup.")

if old in s:
    s = s.replace(old, new)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("reference status note updated")
else:
    print("MISS — 需人工核对")
