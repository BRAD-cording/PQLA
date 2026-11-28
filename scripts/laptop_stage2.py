"""RTX 4060 laptop: pin TensorRT to 10.x, run audit, fetch result."""
import json
import os
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, USER, PWD = "192.168.3.11", "hp", "zhangyb158"
PY = r"C:\Users\HP\AppData\Local\Programs\Python\Python311\python.exe"
REMOTE = r"C:\pqqp_audit"
LOCAL_OUT = r"D:\Harness\pqqp-overlap\models\laptop_audit\laptop_audit.json"


def sh(cli, cmd, timeout=2400, tag=""):
    print(f"\n--- {tag or cmd[:70]} ---")
    _, o, e = cli.exec_command(cmd, timeout=timeout)
    out = o.read().decode("utf-8", "replace").strip()
    err = e.read().decode("utf-8", "replace").strip()
    if out:
        print(out[-1200:])
    if err:
        print("[stderr]", err[-600:])
    return out


cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, username=USER, password=PWD, timeout=20,
            allow_agent=False, look_for_keys=False)

sh(cli, f'"{PY}" -c "import tensorrt as t; print(t.__version__)"', 120, "trt before")
sh(cli, f'"{PY}" -m pip install -q "tensorrt-cu12<11" 2>&1', 2400, "pin TRT <11")
ver = sh(cli, f'"{PY}" -c "import tensorrt as t; print(t.__version__)"', 120, "trt after")
print(">>> pinned version:", ver)

if not ver.startswith("10"):
    print("!! still not 10.x — aborting before running audit")
    cli.close()
    raise SystemExit(1)

cmd = (f'cd /d {REMOTE} && "{PY}" laptop_audit.py --onnx pathmnist_vit.onnx '
       f'pathmnist_r18.onnx --img 28 --out laptop_audit.json')
sh(cli, cmd, 2400, "audit")

sftp = cli.open_sftp()
sftp.get(REMOTE + r"\laptop_audit.json", LOCAL_OUT)
sftp.close()
cli.close()

with open(LOCAL_OUT, encoding="utf-8") as fh:
    data = json.load(fh)
print("\n=== RESULT ===")
print(json.dumps(data, ensure_ascii=False, indent=1))
