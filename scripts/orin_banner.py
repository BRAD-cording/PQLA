"""抓 Orin 的 SSH banner，并重试一次密码认证。"""
import os

import paramiko

HOST = os.environ.get("ORIN_HOST", "192.168.3.42")
PORT = int(os.environ.get("ORIN_PORT", "22"))
USER = os.environ.get("ORIN_USER", "brad")
PASS = os.environ.get("ORIN_PASS", "brad")

transport = paramiko.Transport((HOST, PORT))
transport.start_client(timeout=20)
print("remote_version:", transport.remote_version)
print("cipher:", transport.get_security_options().ciphers[:2])

handler = getattr(transport, "_auth_handler", None)
print("auth_methods:", getattr(handler, "auth_methods", None))

try:
    transport.auth_password(USER, PASS)
    print("AUTH OK")
    chan = transport.open_session()
    chan.exec_command("whoami; hostname; uname -a")
    print(chan.makefile("rb").read().decode("utf-8", "replace"))
except Exception as exc:  # noqa: BLE001
    print("AUTH FAILED:", repr(exc))
finally:
    transport.close()
