from __future__ import annotations

import os
from pathlib import Path

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
LOCAL_PROJECT = Path(r"C:\Users\bbz07\Documents\Codex\2026-05-10\mmwhs-ct-1-ct-2-3\chapter2_heart_deform_umamba")
REMOTE_PROJECT = BASE + "/U-Mamba_mesh/chapter2_heart_deform_umamba"

FILES = [
    "models/heartdeformnets_umamba.py",
    "models/heartdeformnets_losses.py",
    "models/umamba_encoder.py",
    "scripts/train_heartdeformnets_umamba.py",
    "scripts/evaluate_heartdeformnets_umamba.py",
    "scripts/plot_train_history.py",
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
                sftp.put(str(LOCAL_PROJECT / rel), REMOTE_PROJECT + "/" + rel)
                print(f"uploaded {rel}")
        finally:
            sftp.close()
        command = f"""
set -eu
cd {BASE}
PY={BASE}/envs/bin/python
$PY -B - <<'PY'
import sys
sys.path.insert(0, "/RAID5/projects/caoyidi/liqingping/U-Mamba/U-Mamba_mesh/chapter2_heart_deform_umamba")
from models.heartdeformnets_umamba import HeartDeformNetsUMamba, ResidualCNNFeatureEncoder3D
from models.umamba_encoder import load_encoder_from_segmentation_checkpoint
from models.heartdeformnets_losses import heartdeformnets_geometric_loss
import scripts.train_heartdeformnets_umamba as train_script
import scripts.evaluate_heartdeformnets_umamba as eval_script
print("imports ok")
print("cnn model encoder", HeartDeformNetsUMamba(encoder_type="cnn").encoder_type)
PY
"""
        _, stdout, stderr = client.exec_command(command, timeout=120)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        print(out)
        if err:
            print(err)
        raise SystemExit(code)
    finally:
        client.close()


if __name__ == "__main__":
    main()
