"""为每个实验结果目录生成可审计 manifest（M2）。

包含：文件清单 + SHA256、代码文件 hash、git commit/dirty、运行环境版本、生成时间。
供 result-analysis / 审稿人核验"这些数字来自哪份代码、哪个环境"。
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = "/home/ubuntu/pqqp-overlap"
DIRS = ["experiments/sweep30n", "experiments/sweep30", "experiments/batcharch",
        "experiments/edge30", "experiments/normcheck"]
CODE_FILES = ["code/deploy_sweep.py", "code/orin_measure.py", "code/batch_arch.py",
              "code/analyze_sweep.py", "code/build_final2.py", "code/leak_audit_all.py",
              "code/norm_check.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    out = {}
    for key, cmd in (("commit", ["git", "rev-parse", "HEAD"]),
                     ("dirty", ["git", "status", "--porcelain"])):
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20)
            out[key] = (r.stdout or "").strip()[:2000] if key == "dirty" else (r.stdout or "").strip()
        except Exception as exc:  # noqa: BLE001
            out[key] = f"UNAVAILABLE: {exc!r}"
    return out


def env_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "tensorrt", "numpy", "onnx"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "ok")
        except Exception:  # noqa: BLE001
            info[mod] = "MISSING"
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        info["gpu"] = (r.stdout or "").strip().splitlines()
    except Exception:  # noqa: BLE001
        info["gpu"] = "UNAVAILABLE"
    return info


def main():
    gi = git_info()
    ei = env_info()
    codes = {f: (sha256(os.path.join(ROOT, f)) if os.path.exists(os.path.join(ROOT, f)) else "MISSING")
             for f in CODE_FILES}
    for d in DIRS:
        full = os.path.join(ROOT, d)
        if not os.path.isdir(full):
            print(f"[skip] {d} missing")
            continue
        files = []
        for name in sorted(os.listdir(full)):
            p = os.path.join(full, name)
            if os.path.isfile(p):
                files.append({"name": name, "bytes": os.path.getsize(p), "sha256": sha256(p)})
        manifest = {
            "schema": "deploy.manifest.v1",
            "dir": d,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_files": len(files),
            "files": files,
            "code_sha256": codes,
            "git": gi,
            "environment": ei,
        }
        out = os.path.join(full, "manifest.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)
        print(f"[manifest] {d}: {len(files)} files -> manifest.json")


if __name__ == "__main__":
    main()
