from __future__ import annotations

import os
from pathlib import Path

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
LOCAL_ROOT = Path(r"C:\Users\bbz07\Documents\Codex\2026-05-10\mmwhs-ct-1-ct-2-3\chapter2_heart_deform_umamba")
REMOTE_ROOT = f"{BASE}/U-Mamba_mesh/chapter2_heart_deform_umamba"

FILES = [
    "data/heartdeformnets_dataset.py",
    "models/heartdeformnets_umamba.py",
    "scripts/train_heartdeformnets_umamba.py",
    "scripts/evaluate_heartdeformnets_umamba.py",
]


def main() -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=password, timeout=20)
    try:
        sftp = client.open_sftp()
        try:
            for rel in FILES:
                local_path = LOCAL_ROOT / rel
                remote_path = f"{REMOTE_ROOT}/{rel}"
                with sftp.open(remote_path, "w") as remote_file:
                    remote_file.write(local_path.read_text(encoding="utf-8"))
                print(f"synced {rel}")
        finally:
            sftp.close()
        command = f"""
cd {BASE}
PYTHONPYCACHEPREFIX=chapter2_outputs/tmp_pycache envs/bin/python - <<'PY'
import sys
sys.path.insert(0, 'U-Mamba_mesh/chapter2_heart_deform_umamba')
from data.heartdeformnets_dataset import HeartDeformNetsMMWHSDataset
from models.heartdeformnets_umamba import HeartDeformNetsUMamba
print('remote imports ok')
PY
"""
        _, stdout, stderr = client.exec_command(command, timeout=120)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        print(out)
        if err.strip():
            print(err)
        raise SystemExit(code)
    finally:
        client.close()


if __name__ == "__main__":
    main()
