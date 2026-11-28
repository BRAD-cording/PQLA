import glob
import json
import os
import statistics

d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "experiments", "med")
files = sorted(glob.glob(os.path.join(d, "*.json")))
files = [f for f in files if not f.endswith("smoke.json")]

rows = []
for f in files:
    try:
        r = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if "A" not in r:
        continue
    rows.append(r)

print(f"{'data':12s} {'arch':9s} {'seed':>4s} {'baseF1':>7s} | " +
      " | ".join(f"{a['bits']}b{a['prune']}" for a in rows[0]["A"]) if rows else "")
for r in rows:
    cells = " | ".join(f"{a['A']:+.4f}" for a in r["A"])
    print(f"{r['data']:12s} {r['arch']:9s} {r['seed']:4d} {r['base']['macro_f1']:7.4f} | {cells}")

print("\n=== 按 (data, arch) 聚合 ===")
groups = {}
for r in rows:
    for a in r["A"]:
        groups.setdefault((r["data"], r["arch"], a["bits"], a["prune"]), []).append(a["A"])

print(f"{'data':12s} {'arch':9s} {'cfg':8s} {'n':>2s} {'mean_A':>9s} {'sd':>8s} "
      f"{'sign+':>6s} {'sign-':>6s} {'|mean|/sd':>9s}")
for (data, arch, b, p), vals in sorted(groups.items()):
    mu = statistics.mean(vals)
    sd = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
    pos = sum(1 for v in vals if v > 0)
    neg = sum(1 for v in vals if v < 0)
    ratio = abs(mu) / sd if sd and sd > 0 else float("inf")
    print(f"{data:12s} {arch:9s} {b}b/p{p:<4} {len(vals):>2d} {mu:+9.4f} {sd:8.4f} "
          f"{pos:>6d} {neg:>6d} {ratio:9.2f}")

print("\n判读：若同配置跨种子符号不一致（pos>0 且 neg>0）或多组 |mean|/sd < 1，"
      "则顺序效应不稳健，H1 不成立。")
