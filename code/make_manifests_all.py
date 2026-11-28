"""为实验目录生成 manifest.json（文件 SHA-256 + 代码哈希 + git commit + 环境版本）。

回应可复现性审稿人 F1：正文引用的实验目录必须带可核清单。
"""
import hashlib
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = "/home/ubuntu/pqqp-overlap"
DIRS = ["experiments/verify", "experiments/repeat", "experiments/batcharch9",
        "experiments/edge30n", "experiments/post", "experiments/calib"]
CODE = ["code/deploy_sweep.py", "code/verify_int8.py", "code/analyze_stats.py",
        "code/build_tables.py", "code/analyze_repeat.py", "code/check_batch_noop.py",
        "code/compare_norm.py", "code/compare_official.py"]


def sha(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return None


def env_versions():
    out = {}
    for mod in ("torch", "tensorrt", "numpy", "scipy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[mod] = None
    out["python"] = sys.version.split()[0]
    return out


commit = git_commit()
env = env_versions()
code_hash = {c: (sha(os.path.join(ROOT, c)) if os.path.exists(os.path.join(ROOT, c)) else None)
             for c in CODE}

for d in DIRS:
    full = os.path.join(ROOT, d)
    if not os.path.isdir(full):
        print(f"[skip] {d} missing")
        continue
    files = {}
    for name in sorted(os.listdir(full)):
        p = os.path.join(full, name)
        if os.path.isfile(p) and name != "manifest.json":
            files[name] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    man = {
        "dir": d,
        "n_files": len(files),
        "files": files,
        "code_sha256": code_hash,
        "git_commit": commit,
        "environment": env,
        "generated_by": "code/make_manifests_all.py",
    }
    with open(os.path.join(full, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    print(f"[manifest] {d}: {len(files)} files, commit={commit[:8] if commit else None}")
