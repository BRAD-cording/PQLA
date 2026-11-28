"""诊断 Orin 的 SSH 认证方式，并依次尝试 password / keyboard-interactive。

用于排查 "用户名密码都对但 paramiko 认证失败" 的情况：
部分 sshd 只声明 keyboard-interactive，paramiko 的 auth_password 会直接被拒。
"""
import os
import sys

import paramiko

HOST = os.environ.get("ORIN_HOST", "192.168.3.42")
PORT = int(os.environ.get("ORIN_PORT", "22"))
USER = os.environ.get("ORIN_USER", "brad")
PASS = os.environ.get("ORIN_PASS", "")

if not PASS:
    raise SystemExit("ORIN_PASS is not set")

transport = paramiko.Transport((HOST, PORT))
transport.start_client(timeout=20)

handler = getattr(transport, "_auth_handler", None) or getattr(transport, "auth_handler", None)
methods = getattr(handler, "auth_methods", None)
print("server auth methods:", methods)

ok = False

try:
    transport.auth_password(USER, PASS)
    print("[password] OK")
    ok = True
except Exception as exc:  # noqa: BLE001
    print(f"[password] failed: {exc!r}")

if not ok:
    try:
        transport.auth_interactive_dumb(USER, handler=lambda title, instructions, fields: [
            PASS for _ in fields
        ])
        print("[keyboard-interactive] OK")
        ok = True
    except Exception as exc:  # noqa: BLE001
        print(f"[keyboard-interactive] failed: {exc!r}")

if not ok:
    transport.close()
    raise SystemExit("both auth methods failed")

chan = transport.open_session()
chan.exec_command("whoami; hostname; cat /etc/nv_tegra_release 2>/dev/null | head -1; "
                  "python3 -c 'import tensorrt;print(\"TRT\", tensorrt.__version__)' 2>&1 | head -2")
out = chan.makefile("rb").read().decode("utf-8", "replace")
print(out)
transport.close()
