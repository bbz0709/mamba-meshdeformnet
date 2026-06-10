from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pandas as pd
import paramiko

from run_chapter2_surface_metrics import BASE, HOST, PY, REMOTE_METRIC_SCRIPT, USER


LOCAL_ROOT = Path(__file__).resolve().parent
EXP_ROOT = f"{BASE}/chapter2_128_formal_experiments"
ROI_METADATA = f"{BASE}/chapter2_outputs/heartdeformnets_mmwhs_supervision/heart_roi_metadata.json"

MODELS = [
    {
        "name": "128_cnn_baseline",
        "prefix": "cnn_baseline_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32",
    },
    {
        "name": "128_umamba_random_no_segaux",
        "prefix": "umamba_random_no_segaux_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32",
    },
    {
        "name": "128_umamba_pretrained_no_segaux",
        "prefix": "umamba_pretrained_no_segaux_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32",
    },
    {
        "name": "128_umamba_pretrained_segaux_mild",
        "prefix": "umamba_pretrained_segaux_mild_roi_flip_y_regionmap_v2_5fold_40ep_128_mt1000_h32",
    },
]


def remote_exists(client: paramiko.SSHClient, path: str) -> bool:
    sftp = client.open_sftp()
    try:
        try:
            sftp.stat(path)
            return True
        except FileNotFoundError:
            return False
    finally:
        sftp.close()


def run_remote_metrics_128(pred_root: str, out_dir: str) -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=password, timeout=30, banner_timeout=30, auth_timeout=30)
    try:
        out_csv = f"{out_dir}/surface_metrics.csv"
        if remote_exists(client, out_csv):
            print(f"[skip existing] {out_csv}")
            return
        safe_name = (
            pred_root.replace("/", "_")
            .replace("-", "_")
            .replace(".", "_")
            .replace(":", "_")
        )
        remote_tmp = f"{BASE}/chapter2_outputs/tmp_surface_metrics_128_{safe_name}.py"
        command = f"""
set -euo pipefail
cd {BASE}
cat > "{remote_tmp}" <<'PY'
{REMOTE_METRIC_SCRIPT}
PY
mkdir -p "{out_dir}"
{PY} "{remote_tmp}" --pred-root "{pred_root}" --out-csv "{out_csv}" --roi-metadata "{ROI_METADATA}" --space roi --image-shape 128x128x128
"""
        _, stdout, stderr = client.exec_command(command, timeout=7200, get_pty=True)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        print(out)
        if err.strip():
            print(err)
        if code != 0:
            raise SystemExit(code)
    finally:
        client.close()


def read_remote_csv(client: paramiko.SSHClient, remote_path: str) -> pd.DataFrame:
    sftp = client.open_sftp()
    try:
        with sftp.file(remote_path, "r") as f:
            text = f.read().decode("utf-8", errors="replace")
    finally:
        sftp.close()
    return pd.DataFrame(list(csv.DictReader(text.splitlines())))


def main() -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    for model in MODELS:
        eval_root = f"{EXP_ROOT}/{model['prefix']}_eval_summary"
        for fold in range(5):
            pred_root = f"{eval_root}/fold{fold}_val_eval"
            out_dir = f"{eval_root}/surface_metrics_128_fold{fold}"
            print(f"=== {model['name']} 128-grid surface metrics fold{fold} ===")
            run_remote_metrics_128(pred_root, out_dir)

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=password, timeout=30, banner_timeout=30, auth_timeout=30)
    try:
        case_rows = []
        fold_rows = []
        for model in MODELS:
            eval_root = f"{EXP_ROOT}/{model['prefix']}_eval_summary"
            for fold in range(5):
                out_dir = f"{eval_root}/surface_metrics_128_fold{fold}"
                df = read_remote_csv(client, f"{out_dir}/surface_metrics.csv")
                if df.empty:
                    continue
                row = {"model": model["name"], "fold": fold, "num_cases": int(len(df))}
                for col in ["dice", "hd95", "assd"]:
                    values = pd.to_numeric(df[col], errors="coerce")
                    row[f"{col}_mean"] = float(values.mean())
                    row[f"{col}_std"] = float(values.std(ddof=0))
                    row[f"{col}_min"] = float(values.min())
                    row[f"{col}_max"] = float(values.max())
                fold_rows.append(row)
                for _, case in df.iterrows():
                    case_rows.append(
                        {
                            "model": model["name"],
                            "fold": fold,
                            "case_id": case.get("case_id"),
                            "dice": float(case.get("dice", float("nan"))),
                            "hd95": float(case.get("hd95", float("nan"))),
                            "assd": float(case.get("assd", float("nan"))),
                            "pred_voxels": int(float(case.get("pred_voxels", 0))),
                            "gt_voxels": int(float(case.get("gt_voxels", 0))),
                            "pred_path": case.get("pred_path"),
                            "label_path": case.get("label_path"),
                        }
                    )

        out_dir = LOCAL_ROOT / "chapter2_128_all_surface_metrics_128grid_summary"
        out_dir.mkdir(parents=True, exist_ok=True)
        case_df = pd.DataFrame(case_rows)
        fold_df = pd.DataFrame(fold_rows)
        case_df.to_csv(out_dir / "case_metrics.csv", index=False)
        fold_df.to_csv(out_dir / "fold_summary.csv", index=False)

        overall = {}
        for model in MODELS:
            model_cases = case_df[case_df["model"] == model["name"]]
            overall[model["name"]] = {
                "num_cases": int(len(model_cases)),
                "dice_mean": float(model_cases["dice"].mean()),
                "dice_std": float(model_cases["dice"].std(ddof=0)),
                "hd95_mean": float(model_cases["hd95"].mean()),
                "hd95_std": float(model_cases["hd95"].std(ddof=0)),
                "assd_mean": float(model_cases["assd"].mean()),
                "assd_std": float(model_cases["assd"].std(ddof=0)),
            }

        (out_dir / "overall_summary.json").write_text(
            json.dumps(overall, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(overall, indent=2, ensure_ascii=False))
    finally:
        client.close()


if __name__ == "__main__":
    main()
