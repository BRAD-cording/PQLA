"""Upload the edge bundle to the Orin and probe its Python/TensorRT stack."""
import os
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, USER, PWD = "192.168.3.42", "brad", "brad"
LOCAL = r"D:\Harness\pqqp-overlap\edge_bundle"
REMOTE = "pqqp_edge"

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=22, username=USER, password=PWD, timeout=25,
            allow_agent=False, look_for_keys=False)
print("connected to", HOST)

_, o, _ = cli.exec_command(f"mkdir -p ~/{REMOTE} && hostname && uname -m && "
                           "python3 -V && (cat /etc/nv_tegra_release 2>/dev/null | head -1) && "
                           "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1", timeout=60)
print(o.read().decode("utf-8", "replace").strip())

sftp = cli.open_sftp()
for name in os.listdir(LOCAL):
    path = os.path.join(LOCAL, name)
    if not os.path.isfile(path):
        continue
    remote = f"{REMOTE}/{name}"
    sftp.put(path, remote)
    print(f"uploaded {name} ({os.path.getsize(path)/1e6:.1f} MB)")
sftp.close()

PROBE = r"""
import json
out = {}
for mod in ("tensorrt", "torch", "pycuda.driver", "cuda", "numpy"):
    try:
        m = __import__(mod, fromlist=["x"])
        out[mod] = getattr(m, "__version__", "present")
    except Exception as e:
        out[mod] = "MISSING: " + str(e)[:60]
print(json.dumps(out, indent=1))
"""
_, o, e = cli.exec_command(f"cd ~/{REMOTE} && cat > probe.py <<'PYEOF'\n{PROBE}\nPYEOF\n"
                           f"cd ~/{REMOTE} && python3 probe.py", timeout=180)
print(o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace"))
cli.close()
