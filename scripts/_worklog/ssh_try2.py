"""Two targeted username attempts with the supplied password, then stop."""
import sys

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, PWD = "192.168.3.42", "brad"
for user in ("ubuntu", "nvidia"):
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        cli.connect(HOST, port=22, username=user, password=PWD, timeout=15,
                    allow_agent=False, look_for_keys=False, auth_timeout=15)
        _, o, _ = cli.exec_command("hostname; whoami", timeout=20)
        print(f"{user}: SUCCESS ->", o.read().decode().strip())
        cli.close()
        break
    except Exception as exc:  # noqa: BLE001
        print(f"{user}: {str(exc)[:90]}")
        cli.close()
