"""Summarise the real-time measurements into a compact table for the manuscript."""
import json

for path in ("experiments/realtime/realtime_4090d.json", "experiments/realtime/realtime_4090d_224.json"):
    print("=" * 78)
    print(path)
    d = json.load(open(path))
    print("device:", d.get("device"), "| input:", d.get("input", "28x28"))
    hdr = f"{'config':16s} {'p50':>7s} {'p95':>7s} {'p99':>7s} {'p99.9':>7s} {'max':>7s} {'CV%':>6s} {'miss30':>7s} {'miss60':>7s} {'sust fps':>9s}"
    print(hdr)
    for k, v in d["configs"].items():
        if "error" in v:
            print(f"{k:16s} ERROR {v['error'][:40]}")
            continue
        print(f"{k:16s} {v['p50_ms']:7.3f} {v['p95_ms']:7.3f} {v['p99_ms']:7.3f} {v['p999_ms']:7.3f} "
              f"{v['max_ms']:7.3f} {v['cv_pct']:6.2f} {v['miss_rate_30fps_pct']:6.2f}% "
              f"{v['miss_rate_60fps_pct']:6.2f}% {v['sustained']['achieved_fps']:9.1f}")
