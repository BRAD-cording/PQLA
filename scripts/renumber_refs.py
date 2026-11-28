"""重排参考文献编号并更新核实条数。"""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
L = io.open(P, encoding="utf-8").read().splitlines()

start = next(i for i, l in enumerate(L) if l.startswith("## References"))
end = next((i for i in range(start + 1, len(L)) if L[i].startswith("## ")), len(L))

# 收集条目（以 "N. " 开头）
items = []
for i in range(start, end):
    if re.match(r"^\d+\.\s", L[i]):
        items.append((i, re.sub(r"^\d+\.\s*", "", L[i])))

print("found", len(items), "reference entries")

# 重新编号
for n, (idx, body) in enumerate(items, start=1):
    L[idx] = f"{n}. {body}"

# 更新状态行里的条数（scholarly = 去掉两条软件文档）
scholarly = len(items) - 2
for i in range(start, end):
    if L[i].startswith("> Status:"):
        L[i] = L[i].replace("all six scholarly references", f"all {scholarly} scholarly references")
        print("status ->", L[i][:80])
        break

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("renumbered")
