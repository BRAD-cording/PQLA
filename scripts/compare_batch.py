"""比较 dense 与 2:4 稀疏在 batch=1/8/32 下的 per-sample 延迟。"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r"experiments/deploy/batch_path.json"
with open(path, encoding="utf-8") as fh:
    d = json.load(fh)

m = {(r["variant"], r["prec"], r["batch"]): r for r in d["matrix"]}
batches = sorted({r["batch"] for r in d["matrix"]})
precs = [p for p in ("fp32", "fp16", "int8") if any(k[1] == p for k in m)]

print(f"{'batch':>5} | {'prec':>4} | {'dense ms/sample':>15} | {'s24 ms/sample':>13} | {'speedup':>7}")
print("-" * 62)
rows = []
for b in batches:
    for p in precs:
        de = m.get(("dense", p, b))
        sp = m.get(("s24", p, b))
        if not de or not sp:
            continue
        r = de["ms_per_sample"] / sp["ms_per_sample"]
        rows.append((b, p, de["ms_per_sample"], sp["ms_per_sample"], r))
        print(f"{b:>5} | {p:>4} | {de['ms_per_sample']:>15.4f} | {sp['ms_per_sample']:>13.4f} | {r:>6.2f}x")

print()
for p in precs:
    sub = [(b, r) for b, pp, _, _, r in rows if pp == p]
    if len(sub) >= 2:
        print(f"{p}: 稀疏收益 batch1={sub[0][1]:.2f}x -> batch{sub[-1][0]}={sub[-1][1]:.2f}x")
