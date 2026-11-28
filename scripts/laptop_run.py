"""在 Windows laptop（RTX 4060, 8 GB）上一键执行 INT8 审计。

用法::

    python laptop_run.py --host 192.168.3.11 --user <user> --password <pwd>

流程：验 GPU → 建目录 → 上传 ONNX+脚本 → 装 tensorrt/numpy → 跑审计 → 取回 JSON。
"""
import argparse
import json
import os
import sys
import time

import paramiko

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOCAL = r"D:\Harness\pqqp-overlap\models\laptop_audit"
REMOTE = "C:/pqqp_audit"
FILES = ["laptop_audit.py", "pathmnist_vit.onnx", "pathmnist_r18.onnx"]


def run(cli, cmd, timeout=1800, tag=""):
    print(f"\n--- {tag or cmd[:60]} ---")
    _, stdout, stderr = cli.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    if out.strip():
        print(out.strip()[-1500:])
    if err.strip():
        print("[stderr]", err.strip()[-600:])
    return out, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--port", type=int, default=22)
    args = ap.parse_args()

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(args.host, port=args.port, username=args.user,
                password=args.password, timeout=20)
    print(f"connected to {args.host} as {args.user}")

    run(cli, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
        tag="GPU")

    run(cli, f'if not exist "{REMOTE}" mkdir "{REMOTE}"', tag="mkdir")
    sftp = cli.open_sftp()
    for f in FILES:
        src = os.path.join(LOCAL, f)
        dst = f"{REMOTE}/{f}"
        t0 = time.time()
        sftp.put(src, dst)
        print(f"[upload] {f}  {os.path.getsize(src)/1e6:.1f} MB  {time.time()-t0:.1f}s")
    sftp.close()

    run(cli, f'cd /d "{REMOTE}" && python -m pip install -q --upgrade tensorrt numpy 2>&1',
        timeout=2400, tag="pip install tensorrt numpy")

    run(cli, f'cd /d "{REMOTE}" && python laptop_audit.py --onnx pathmnist_vit.onnx '
             f'pathmnist_r18.onnx --img 28 --out laptop_audit.json',
        timeout=2400, tag="audit")

    sftp = cli.open_sftp()
    local_out = os.path.join(LOCAL, "laptop_audit.json")
    try:
        sftp.get(f"{REMOTE}/laptop_audit.json", local_out)
        print(f"\n[done] fetched {local_out}")
        with open(local_out, encoding="utf-8") as fh:
            print(json.dumps(json.load(fh), ensure_ascii=False, indent=1))
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not fetch result: {exc}")
    sftp.close()
    cli.close()


if __name__ == "__main__":
    main()
