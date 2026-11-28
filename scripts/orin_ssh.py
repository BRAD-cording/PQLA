"""通过密码 SSH 在 Orin 上执行命令。

用法：设置环境变量 ORIN_HOST / ORIN_PASS（可选 ORIN_USER），然后
    python scripts/orin_ssh.py "命令"
用户名未指定时按候选列表依次尝试，成功后打印所用用户。
"""
import os
import sys

import paramiko

HOST = os.environ.get("ORIN_HOST", "192.168.3.42")
PASS = os.environ.get("ORIN_PASS", "")
PORT = int(os.environ.get("ORIN_PORT", "22"))
CANDIDATES = ([os.environ["ORIN_USER"]] if os.environ.get("ORIN_USER")
              else ["nvidia", "ubuntu", "jetson", "admin"])

command = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "hostname"
timeout = float(os.environ.get("ORIN_TIMEOUT", "120"))


def run(user):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=user, password=PASS,
                   timeout=15, banner_timeout=20, auth_timeout=20,
                   look_for_keys=False, allow_agent=False)
    transport = client.get_transport()
    transport.set_keepalive(15)
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    client.close()
    return out, err, rc


if not PASS:
    raise SystemExit("ORIN_PASS is not set")

last = None
for user in CANDIDATES:
    try:
        out, err, rc = run(user)
        print(f"[user={user}] rc={rc}")
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        if err:
            print("[stderr]", err, end="" if err.endswith("\n") else "\n")
        sys.exit(0)
    except paramiko.AuthenticationException as exc:
        last = exc
        print(f"[user={user}] auth failed")
    except Exception as exc:  # noqa: BLE001
        last = exc
        print(f"[user={user}] error: {exc!r}")

raise SystemExit(f"all users failed; last error: {last!r}")
