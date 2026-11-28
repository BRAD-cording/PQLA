"""从 Orin 拉取文件到本地。用法：python scripts/orin_get.py <远程文件1> [...] --dest <本地目录>"""
import os
import sys
import time

import paramiko

HOST = os.environ.get("ORIN_HOST", "192.168.3.42")
PORT = int(os.environ.get("ORIN_PORT", "22"))
USER = os.environ.get("ORIN_USER", "brad")
PASS = os.environ.get("ORIN_PASS", "")

args = sys.argv[1:]
dest = "."
if "--dest" in args:
    i = args.index("--dest")
    dest = args[i + 1]
    args = args[:i] + args[i + 2:]

os.makedirs(dest, exist_ok=True)

transport = paramiko.Transport((HOST, PORT))
transport.start_client(timeout=20)
transport.auth_password(USER, PASS)
sftp = paramiko.SFTPClient.from_transport(transport)

for remote in args:
    local = os.path.join(dest, os.path.basename(remote))
    t0 = time.time()
    sftp.get(remote, local)
    size = os.path.getsize(local) / 1024
    print(f"[get] {os.path.basename(remote)}  {size:.1f}KB  {time.time()-t0:.2f}s", flush=True)

transport.close()
