"""Connect with the supplied credentials, upload the bundle, and probe the stack."""
import os
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, USER, PWD = "192.168.3.42", "brad", "12345678"
LOCAL = r"D:\Harness\pqqp-overlap\edge_bundle"
REMOTE = "pqqp_edge"

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=22, username=USER, password=PWD, timeout=25,
            allow_agent=False, look_for_keys=False, auth_timeout=25)
print("connected")

_, o, _ = cli.exec_command(
    "hostname; uname -m; python3 -V; "
    "(grep -m1 'PRETTY_NAME' /etc/os-release); "
    "(cat /etc/nv_tegra_release 2>/dev/null | head -1); "
    "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1; "
    "free -g | head -2", timeout=60)
print(o.read().decode("utf-8", "replace").strip())

sftp = cli.open_sftp()
_, o, _ = cli.exec_command(f"mkdir -p ~/{REMOTE}", timeout=30)
o.read()
for name in sorted(os.listdir(LOCAL)):
    path = os.path.join(LOCAL, name)
    if not os.path.isfile(path):
        continue
    sftp.put(path, f"{REMOTE}/{name}")
    print(f"uploaded {name} ({os.path.getsize(path)/1e6:.1f} MB)")
sftp.close()

PROBE = ("import json\n"
         "out={}\n"
         "for m in ('tensorrt','torch','pycuda.driver','cuda','numpy','onnx'):\n"
         "    try:\n"
         "        x=__import__(m, fromlist=['y']); out[m]=getattr(x,'__version__','present')\n"
         "    except Exception as e:\n"
         "        out[m]='MISSING'\n"
         "print(json.dumps(out, indent=1))\n")
_, o, e = cli.exec_command(f"cd ~/{REMOTE} && cat > probe.py <<'PYEOF'\n{PROBE}PYEOF\n"
                           f"cd ~/{REMOTE} && python3 probe.py", timeout=180)
print(o.read().decode("utf-8", "replace") + e.read().decode("utf-8", "replace"))
cli.close()
