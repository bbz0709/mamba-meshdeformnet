from __future__ import annotations

import os

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
EXP_ROOT = f"{BASE}/chapter2_128_formal_experiments"
PREFIX = "umamba_random_no_segaux_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32"
TRAIN_PREFIX = f"{EXP_ROOT}/{PREFIX}"
EVAL_ROOT = f"{EXP_ROOT}/{PREFIX}_eval_summary"
REMOTE_SCRIPT = f"{EXP_ROOT}/{PREFIX}_eval.sh"
LOG_PATH = f"{EVAL_ROOT}/run_eval.log"
PID_PATH = f"{EVAL_ROOT}/run_eval.pid"


def main() -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST,
        username=USER,
        password=password,
        timeout=30,
        banner_timeout=30,
        auth_timeout=30,
    )
    try:
        script = f"""#!/usr/bin/env bash
set -euo pipefail
cd {BASE}
mkdir -p {EVAL_ROOT}
LOG={LOG_PATH}
PY={BASE}/envs/bin/python
MESH=chapter2_outputs/heartdeformnets_mesh_info/mmwhs_task1_mesh_info_h32.pt
ROI=chapter2_outputs/heartdeformnets_mmwhs_supervision/heart_roi_metadata.json
SCRIPT=U-Mamba_mesh/chapter2_heart_deform_umamba/scripts/evaluate_heartdeformnets_umamba.py
for FOLD in 0 1 2 3 4; do
  echo "==== eval 128 random no-segaux fold${{FOLD}} start $(date) ====" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=2 "$PY" "$SCRIPT" \
    --manifest chapter2_outputs/heartdeformnets_mmwhs_supervision/folds/fold${{FOLD}}_val_manifest.json \
    --mesh-info "$MESH" \
    --checkpoint {TRAIN_PREFIX}_fold${{FOLD}}/heartdeformnets_umamba_best.pt \
    --out-dir {EVAL_ROOT}/fold${{FOLD}}_val_eval \
    --image-shape 128x128x128 \
    --roi-metadata "$ROI" \
    --space roi \
    --export-spaces raw roi \
    --encoder-type umamba \
    --max-target-points 1000 \
    --max-step 0.04 | tee -a "$LOG"
  echo "==== eval 128 random no-segaux fold${{FOLD}} done $(date) ====" | tee -a "$LOG"
done
echo "==== eval 128 random no-segaux done $(date) ====" | tee -a "$LOG"
"""
        command = (
            f"mkdir -p {EVAL_ROOT}\n"
            f"cat > {REMOTE_SCRIPT} <<'EOF'\n{script}\nEOF\n"
            f"chmod +x {REMOTE_SCRIPT}\n"
            f"nohup {REMOTE_SCRIPT} > {LOG_PATH}.launcher 2>&1 < /dev/null & "
            f"echo $! > {PID_PATH}\n"
            f"cat {PID_PATH}\n"
        )
        _, stdout, stderr = client.exec_command(command, timeout=120, get_pty=True)
        out = stdout.read().decode("utf-8", errors="replace").strip()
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
