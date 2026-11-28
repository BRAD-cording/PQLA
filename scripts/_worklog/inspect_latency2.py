"""Print one edge and one workstation result record in full to see available percentiles."""
import glob
import json

for pat in ("experiments/edge30n/e2e30n_bloodmnist_r18.json",
            "experiments/sweep30n/*.json"):
    paths = sorted(glob.glob(pat))[:1] if "*" not in pat else sorted(glob.glob(pat))[:1]
    for path in paths:
        print("=" * 70)
        print(path)
        d = json.load(open(path))
        print(json.dumps(d, indent=1)[:1400])
