"""把若干本地文件上传到 Orin 的指定目录（SFTP，带进度输出）。

用法：python scripts/orin_put.py <远程目录> <本地文件1> [本地文件2 ...]
"""
import os
import sys

import paramiko

HOST = os.environ.get("ORIN_HOST", "192.168.3.42")
PORT = int(os.environ.get("ORIN_PORT", "22"))
USER = os.environ.get("ORIN_USER", "brad")
PASS = os.environ.get("ORIN_PASS", "")

if len(sys.argv) < 3:
    raise SystemExit("usage: orin_put.py <remote_dir> <local_file...>")

remote_dir = sys.argv[1]
locals_ = sys.argv[2:]

transport = paramiko.Transport((HOST, PORT))
transport.start_client(timeout=20)
transport.auth_password(USER, PASS)
sftp = paramiko.SFTPClient.from_transport(transport)


def mkdirs(path):
    parts = path.strip("/").split("/")
    cur = ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


mkdirs(remote_dir)

for local in locals_:
    name = os.path.basename(local)
    remote = remote_dir.rstrip("/") + "/" + name
    size = os.path.getsize(local) / (1024 * 1024)
    t0 = __import__("time").time()
    sftp.put(local, remote)
    dt = max(__import__("time").time() - t0, 1e-6)
    print(f"[put] {name}  {size:.1f}MB  {size/dt:.1f}MB/s", flush=True)

print("[done]", len(locals_), "files ->", remote_dir)
transport.close()
