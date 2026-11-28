"""逐条送 idea-critique 否决门，并用官方 score_aggregate 出判决。"""
import json
import os
import subprocess
import sys

BASE = r"D:\Harness\pqqp-overlap"
SK = r"C:\Users\Administrator\.agents\skills\light-idea-critique\scripts"
PY = sys.executable
sys.path.insert(0, SK)
import score_aggregate as sa  # noqa: E402

data = json.load(open(os.path.join(BASE, "docs", "critique_input.json"), encoding="utf-8"))
outdir = os.path.join(BASE, "docs", "critique")
os.makedirs(outdir, exist_ok=True)

rows = []
for c in data["critique"]:
    cid = c["id"]
    one = dict(c)
    one["direction"] = data["direction"]
    one_path = os.path.join(outdir, f"{cid}.json")
    json.dump(one, open(one_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    rep = os.path.join(outdir, f"{cid}.findings.json")
    vo = os.path.join(outdir, f"{cid}.verdict.json")
    proc = subprocess.run(
        [PY, os.path.join(SK, "fatal_flaw_gate.py"),
         "--critique", one_path,
         "--gen-selfcheck", os.path.join(BASE, "docs", "gen_selfcheck.json"),
         "--report", rep, "--json-out", vo],
        capture_output=True, text=True, encoding="utf-8", errors="ignore")

    v = None
    if os.path.exists(vo):
        try:
            v = json.load(open(vo, encoding="utf-8"))
        except Exception:
            v = None

    nv = (v or {}).get("novelty_report") or {}
    gate = sa.decide(c["scores"],
                     unresolved_critical=bool(c.get("unresolved_critical")),
                     novelty_prior=c.get("novelty_prior"))
    rows.append({
        "id": cid,
        "weighted": round(gate.weighted, 2),
        "overall": gate.overall,
        "decision": gate.decision,
        "reasons": gate.reasons[:3],
        "overall_novelty": nv.get("overall_novelty"),
        "high_flags": nv.get("high_flag_count"),
        "gate_rc": proc.returncode,
    })

print(f"{'id':4s} {'weighted':>9s} {'overall':>8s} {'decision':22s} {'novelty':14s} {'flags':>5s}")
for r in rows:
    print(f"{r['id']:4s} {r['weighted']:9.2f} {r['overall']:8d} {r['decision']:22s} "
          f"{str(r['overall_novelty']):14s} {str(r['high_flags']):>5s}")
    if r["reasons"]:
        print(f"      reasons: {' | '.join(r['reasons'])}")

json.dump(rows, open(os.path.join(BASE, "docs", "critique_summary.json"), "w",
                     encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nwrote docs/critique_summary.json")
