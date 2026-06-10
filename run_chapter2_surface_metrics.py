from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
PY = f"{BASE}/envs/bin/python"


REMOTE_METRIC_SCRIPT = r"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import vtk
from vtk.util import numpy_support
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.transform import resize


def affine_to_voxel_index(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(affine)
    homo = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    vox = homo @ inv.T
    return vox[:, :3]


def load_polydata(path: Path) -> vtk.vtkPolyData:
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    poly = vtk.vtkPolyData()
    poly.DeepCopy(reader.GetOutput())
    return poly


def polydata_to_binary_mask(poly: vtk.vtkPolyData, shape: tuple[int, int, int]) -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, int(shape[0]))
    ys = np.linspace(-1.0, 1.0, int(shape[1]))
    zs = np.linspace(-1.0, 1.0, int(shape[2]))
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(grid.astype(np.float64), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)

    selector = vtk.vtkSelectEnclosedPoints()
    selector.SetSurfaceData(poly)
    selector.SetInputData(pd)
    selector.Update()
    output = selector.GetOutput()
    arr = numpy_support.vtk_to_numpy(output.GetPointData().GetArray("SelectedPoints"))
    return arr.reshape(shape).astype(bool)


def surface_points(mask: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1, :, 1] = True
    structure[:, 1, 1] = True
    structure[1, 1, :] = True
    surface = mask & ~binary_erosion(mask, structure=structure, border_value=0)
    pts = np.argwhere(surface)
    if pts.size == 0:
        return pts.astype(np.float64)
    return pts.astype(np.float64) * np.array(spacing, dtype=np.float64)


def hausdorff95_and_assd(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, float, float]) -> tuple[float, float]:
    pred_surf = surface_points(pred, spacing)
    gt_surf = surface_points(gt, spacing)
    if pred_surf.size == 0 or gt_surf.size == 0:
        return float("nan"), float("nan")

    gt_dt = distance_transform_edt(~gt, sampling=spacing)
    pred_dt = distance_transform_edt(~pred, sampling=spacing)

    pred_pts = np.argwhere(pred & ~binary_erosion(pred, border_value=0))
    gt_pts = np.argwhere(gt & ~binary_erosion(gt, border_value=0))
    if pred_pts.size == 0 or gt_pts.size == 0:
        return float("nan"), float("nan")

    pred_to_gt = gt_dt[tuple(pred_pts.T)]
    gt_to_pred = pred_dt[tuple(gt_pts.T)]
    all_dists = np.concatenate([pred_to_gt, gt_to_pred], axis=0)
    hd95 = float(np.percentile(all_dists, 95))
    assd = float((pred_to_gt.mean() + gt_to_pred.mean()) / 2.0)
    return hd95, assd


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    inter = np.logical_and(pred, gt).sum()
    return float(2.0 * inter / denom)


def case_label_map(roi_meta: dict) -> dict[str, Path]:
    return {c["case_id"]: Path(c["label"]) for c in roi_meta["cases"]}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--roi-metadata", required=True)
    parser.add_argument("--space", choices=["raw", "roi"], default="roi")
    parser.add_argument("--image-shape", default="64x64x64")
    args = parser.parse_args()

    pred_root = Path(args.pred_root)
    out_csv = Path(args.out_csv)
    roi_meta = json.loads(Path(args.roi_metadata).read_text(encoding="utf-8"))
    label_map = case_label_map(roi_meta)
    image_shape = tuple(int(v) for v in args.image_shape.split("x"))

    rows = []
    pattern = "*_heartdeformnets_umamba_pred_roi.vtp" if args.space == "roi" else "*_heartdeformnets_umamba_pred.vtp"
    for pred_path in sorted(pred_root.rglob(pattern)):
        case_id = pred_path.name.split("_")[0]
        if case_id not in label_map:
            continue
        label_path = label_map[case_id]
        label_img = nib.load(str(label_path))
        label_arr = np.asarray(label_img.dataobj)
        spacing = tuple(float(abs(v)) for v in roi_meta["cases"][0]["raw_spacing"])
        crop_start = None
        crop_end = None
        if len(roi_meta["cases"]) > 0:
            for c in roi_meta["cases"]:
                if c["case_id"] == case_id:
                    spacing = tuple(float(abs(v)) for v in c["raw_spacing"])
                    crop_start = tuple(int(v) for v in c["crop_start"])
                    crop_end = tuple(int(v) for v in c["crop_end"])
                    break
        if crop_start is None or crop_end is None:
            continue
        gt_crop = label_arr[
            crop_start[0] : crop_end[0],
            crop_start[1] : crop_end[1],
            crop_start[2] : crop_end[2],
        ] > 0
        gt = resize(
            gt_crop.astype(np.float32),
            image_shape,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(bool)

        poly = load_polydata(pred_path)
        points = numpy_support.vtk_to_numpy(poly.GetPoints().GetData())
        if points.size == 0:
            continue
        if args.space == "roi":
            pred = polydata_to_binary_mask(poly, image_shape)
        else:
            affine = np.asarray(label_img.affine, dtype=np.float64)
            vox_points = affine_to_voxel_index(points, affine)
            pts = vtk.vtkPoints()
            pts.SetData(numpy_support.numpy_to_vtk(vox_points.astype(np.float64), deep=True))
            poly_vox = vtk.vtkPolyData()
            poly_vox.DeepCopy(poly)
            poly_vox.SetPoints(pts)
            pred = polydata_to_binary_mask(poly_vox, image_shape)
        dice = dice_score(pred, gt)
        step = 2.0 / float(image_shape[0] - 1)
        hd95, assd = hausdorff95_and_assd(pred, gt, (step, step, step))
        rows.append(
            {
                "case_id": case_id,
                "pred_path": str(pred_path),
                "label_path": str(label_path),
                "dice": dice,
                "hd95": hd95,
                "assd": assd,
                "pred_voxels": int(pred.sum()),
                "gt_voxels": int(gt.sum()),
            }
        )
        print(
            f"{case_id} dice={dice:.6f} hd95={hd95:.6f} assd={assd:.6f} "
            f"pred_voxels={int(pred.sum())} gt_voxels={int(gt.sum())}"
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["case_id"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    if rows:
        summary = {
            "dice_mean": float(np.mean([r["dice"] for r in rows])),
            "dice_std": float(np.std([r["dice"] for r in rows])),
            "hd95_mean": float(np.mean([r["hd95"] for r in rows])),
            "hd95_std": float(np.std([r["hd95"] for r in rows])),
            "assd_mean": float(np.mean([r["assd"] for r in rows])),
            "assd_std": float(np.std([r["assd"] for r in rows])),
            "num_cases": len(rows),
        }
    out_json = out_csv.with_suffix(".json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
"""


def run_remote_metrics(pred_root: str, out_dir: str, roi_metadata: str) -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=password, timeout=30, banner_timeout=30, auth_timeout=30)
    try:
        remote_tmp = f"{BASE}/chapter2_outputs/tmp_surface_metrics_{abs(hash(pred_root))}.py"
        command = f"""
set -euo pipefail
cd {BASE}
cat > "{remote_tmp}" <<'PY'
{REMOTE_METRIC_SCRIPT}
PY
mkdir -p "{out_dir}"
{PY} "{remote_tmp}" --pred-root "{pred_root}" --out-csv "{out_dir}/surface_metrics.csv" --roi-metadata "{roi_metadata}" --space roi --image-shape 64x64x64
"""
        _, stdout, stderr = client.exec_command(command, timeout=7200, get_pty=True)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        print(out)
        if err.strip():
            print(err)
        raise SystemExit(code)
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--roi-metadata", default=f"{BASE}/chapter2_outputs/heartdeformnets_mmwhs_supervision/heart_roi_metadata.json")
    args = parser.parse_args()
    run_remote_metrics(args.pred_root, args.out_dir, args.roi_metadata)


if __name__ == "__main__":
    main()
