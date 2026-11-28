"""Diagnose which SSH auth methods the Orin offers, then try password and keyboard-interactive."""
import socket
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, USER, PWD = "192.168.3.42", "brad", "brad"

# what does the server advertise?
sock = socket.create_connection((HOST, 22), timeout=15)
t = paramiko.Transport(sock)
t.start_client(timeout=15)
print("server banner:", t.remote_version)
try:
    t.auth_none(USER)
except paramiko.BadAuthenticationType as exc:
    print("allowed auth methods:", exc.allowed_types)
except Exception as exc:  # noqa: BLE001
    print("auth_none:", str(exc)[:120])
t.close()

# try password
for method in ("password", "keyboard-interactive"):
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        cli.connect(HOST, port=22, username=USER, password=PWD, timeout=20,
                    allow_agent=False, look_for_keys=False,
                    auth_timeout=20,
                    disabled_algorithms=None)
        _, o, _ = cli.exec_command("hostname; uname -m; python3 -V", timeout=30)
        print(f"[{method}] SUCCESS ->", o.read().decode().strip().replace("\n", " | "))
        cli.close()
        break
    except Exception as exc:  # noqa: BLE001
        print(f"[{method}] failed: {str(exc)[:110]}")
        try:
            cli.close()
        except Exception:  # noqa: BLE001
            pass
