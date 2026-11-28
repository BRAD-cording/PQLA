"""Show what the raw measurement JSONs actually contain (latency percentiles? per-inference arrays?)."""
import glob
import json
import os

for path in sorted(glob.glob("experiments/verify/*.json"))[:2] + sorted(glob.glob("experiments/edge30n/*.json"))[:2]:
    print("=" * 70)
    print(path, os.path.getsize(path), "bytes")
    d = json.load(open(path))
    if isinstance(d, dict):
        for k, v in list(d.items())[:20]:
            if isinstance(v, list):
                print(f"  {k}: list[{len(v)}] sample={v[:3]}")
            elif isinstance(v, dict):
                print(f"  {k}: dict keys={list(v)[:8]}")
            else:
                print(f"  {k}: {v}")
    elif isinstance(d, list):
        print("  top-level list, len", len(d), "first:", json.dumps(d[0])[:300])
