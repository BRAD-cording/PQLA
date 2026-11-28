"""在 Orin 上上传脚本并执行（避开一切 shell 引号问题）。

用法：
    python scripts/orin_run_script.py <本地脚本> [远程路径]
环境变量：ORIN_HOST / ORIN_PORT / ORIN_USER / ORIN_PASS
"""
import os
import sys

import paramiko

HOST = os.environ.get("ORIN_HOST", "192.168.3.42")
PORT = int(os.environ.get("ORIN_PORT", "22"))
USER = os.environ.get("ORIN_USER", "brad")
PASS = os.environ.get("ORIN_PASS", "")
TIMEOUT = float(os.environ.get("ORIN_TIMEOUT", "600"))

local = sys.argv[1]
remote = sys.argv[2] if len(sys.argv) > 2 else "/tmp/" + os.path.basename(local)

transport = paramiko.Transport((HOST, PORT))
transport.start_client(timeout=20)
transport.auth_password(USER, PASS)

sftp = paramiko.SFTPClient.from_transport(transport)
sftp.put(local, remote)
sftp.chmod(remote, 0o755)
print(f"[uploaded] {local} -> {remote}", flush=True)

chan = transport.open_session()
chan.settimeout(TIMEOUT)
chan.exec_command(f"bash {remote}")

out = chan.makefile("rb")
for raw in iter(out.readline, b""):
    sys.stdout.write(raw.decode("utf-8", "replace"))
    sys.stdout.flush()

rc = chan.recv_exit_status()
print(f"\n[exit] {rc}", flush=True)
transport.close()
sys.exit(0 if rc == 0 else 1)
