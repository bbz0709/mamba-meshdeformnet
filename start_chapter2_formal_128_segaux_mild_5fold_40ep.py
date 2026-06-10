from __future__ import annotations

import os

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
EXP_ROOT = f"{BASE}/chapter2_128_formal_experiments"
PREFIX = "umamba_pretrained_segaux_mild_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32"
REMOTE_SCRIPT = f"{EXP_ROOT}/{PREFIX}.sh"
REMOTE_LOG = f"{EXP_ROOT}/{PREFIX}.log"
PID_PATH = f"{EXP_ROOT}/{PREFIX}.pid"


RUN_SCRIPT = r"""#!/usr/bin/env bash
set -eu
cd /RAID5/projects/caoyidi/liqingping/U-Mamba
PY=/RAID5/projects/caoyidi/liqingping/U-Mamba/envs/bin/python
SCRIPTS=U-Mamba_mesh/chapter2_heart_deform_umamba/scripts
MESH=chapter2_outputs/heartdeformnets_mesh_info/mmwhs_task1_mesh_info_h32.pt
ROI=chapter2_outputs/heartdeformnets_mmwhs_supervision/heart_roi_metadata.json
EXP_ROOT=/RAID5/projects/caoyidi/liqingping/U-Mamba/chapter2_128_formal_experiments
PREFIX=${EXP_ROOT}/umamba_pretrained_segaux_mild_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32
SEG_PREFIX=ablation/outputs/umamba_b4_b3_plus_aopa_tversky
MAP=(--region-label-map 1:5 2:3 3:1 4:4 5:2 6:6 7:7)

mkdir -p "$EXP_ROOT"

for FOLD in 0 1 2 3 4; do
  OUT=${PREFIX}_fold${FOLD}
  CKPT=${SEG_PREFIX}/fold_${FOLD}/best_model.pt
  echo "==== 128 segaux mild fold${FOLD} start $(date) ===="
  echo "out_dir=${OUT}"
  echo "seg_checkpoint=${CKPT}"
  test -f "$CKPT"
  mkdir -p "$OUT"
  $PY $SCRIPTS/plot_train_history.py \
    --history "$OUT/train_history.json" \
    --out "$OUT/training_curves.png" \
    --watch \
    --interval 30 > "$OUT/plot_train_history.log" 2>&1 &
  PLOT_PID=$!
  CUDA_VISIBLE_DEVICES=2 $PY $SCRIPTS/train_heartdeformnets_umamba.py \
    --manifest chapter2_outputs/heartdeformnets_mmwhs_supervision/folds/fold${FOLD}_train_manifest.json \
    --val-manifest chapter2_outputs/heartdeformnets_mmwhs_supervision/folds/fold${FOLD}_val_manifest.json \
    --mesh-info "$MESH" \
    --out-dir "$OUT" \
    --image-shape 128x128x128 \
    --roi-metadata "$ROI" \
    --space roi \
    --max-target-points 1000 \
    --max-step 0.04 \
    --epochs 40 \
    --lr 3e-5 \
    --encoder-type umamba \
    --init-encoder seg-pretrained \
    --seg-checkpoint "$CKPT" \
    --encoder-lr-scale 0.1 \
    --freeze-encoder-epochs 0 \
    --seg-aux-loss-weight 0.03 \
    --seg-aux-bce-weight 1.0 \
    --seg-aux-dice-weight 1.0 \
    "${MAP[@]}"
  $PY $SCRIPTS/plot_train_history.py \
    --history "$OUT/train_history.json" \
    --out "$OUT/training_curves.png"
  kill "$PLOT_PID" >/dev/null 2>&1 || true
  echo "==== 128 segaux mild fold${FOLD} done $(date) ===="
done
echo "==== 128 segaux mild 5fold done $(date) ===="
"""


def main() -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=password, timeout=30, banner_timeout=30, auth_timeout=30)
    try:
        client.exec_command(f"mkdir -p {EXP_ROOT}", timeout=30)[1].channel.recv_exit_status()
        sftp = client.open_sftp()
        try:
            with sftp.open(REMOTE_SCRIPT, "w") as f:
                f.write(RUN_SCRIPT)
        finally:
            sftp.close()
        command = (
            f"cd {BASE} && chmod +x {REMOTE_SCRIPT} && "
            f"nohup {REMOTE_SCRIPT} > {REMOTE_LOG} 2>&1 < /dev/null & "
            f"echo $! > {PID_PATH} && cat {PID_PATH}"
        )
        _, stdout, stderr = client.exec_command(command, timeout=60)
        out = stdout.read().decode("utf-8", errors="replace").strip()
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        print(f"pid={out}")
        print(f"exp_root={EXP_ROOT}")
        print(f"log={REMOTE_LOG}")
        if err.strip():
            print(err)
        raise SystemExit(code)
    finally:
        client.close()


if __name__ == "__main__":
    main()
