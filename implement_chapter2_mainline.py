from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(r"C:\Users\bbz07\Documents\Codex\2026-05-10\mmwhs-ct-1-ct-2-3")
CH2 = ROOT / "chapter2_heart_deform_umamba"

FILES: dict[Path, str] = {}

FILES[CH2 / "scripts" / "prepare_heartdeformnets_mmwhs_supervision.py"] = r'''from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STRUCTURES = {
    "1": "LV",
    "2": "RV",
    "3": "LA",
    "4": "RA",
    "5": "Myo",
    "6": "AO",
    "7": "PA",
}


def read_vtp_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(reader.GetOutput())
    tri.Update()
    poly = tri.GetOutput()
    points = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
    raw = vtk_to_numpy(poly.GetPolys().GetData()).astype(np.int64)
    faces = []
    offset = 0
    while offset < raw.size:
        n = int(raw[offset])
        ids = raw[offset + 1 : offset + 1 + n]
        if n == 3:
            faces.append(ids)
        offset += n + 1
    if not faces:
        raise ValueError(f"No triangle faces found in {path}")
    return points, np.asarray(faces, dtype=np.int64)


def sample_surface(points: np.ndarray, faces: np.ndarray, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    tri = points[faces]
    v0 = tri[:, 1] - tri[:, 0]
    v1 = tri[:, 2] - tri[:, 0]
    cross = np.cross(v0, v1)
    area = np.linalg.norm(cross, axis=1) * 0.5
    valid = area > 1e-8
    if not np.any(valid):
        raise ValueError("Mesh has no non-degenerate triangles.")
    tri = tri[valid]
    cross = cross[valid]
    area = area[valid]
    prob = area / area.sum()
    face_ids = rng.choice(tri.shape[0], size=n_samples, replace=True, p=prob)
    chosen = tri[face_ids]
    u = rng.random(n_samples, dtype=np.float32)
    v = rng.random(n_samples, dtype=np.float32)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    samples = chosen[:, 0] + u[:, None] * (chosen[:, 1] - chosen[:, 0]) + v[:, None] * (chosen[:, 2] - chosen[:, 0])
    normals = cross[face_ids]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    return samples.astype(np.float32), normals.astype(np.float32)


def case_sort_key(path: Path) -> str:
    return path.name.split("_", 1)[0]


def build_case(
    case_id: str,
    mesh_target_root: Path,
    image_dir: Path,
    out_root: Path,
    samples_per_structure: int,
    seed: int,
    force: bool,
) -> dict:
    case_dir = mesh_target_root / f"{case_id}_largest_pad2" / "meshes"
    if not case_dir.exists():
        raise FileNotFoundError(f"Missing cleaned mesh target dir: {case_dir}")
    image = image_dir / f"{case_id}_image.nii.gz"
    if not image.exists():
        raise FileNotFoundError(f"Missing image: {image}")

    out_case_dir = out_root / case_id
    out_case_dir.mkdir(parents=True, exist_ok=True)
    sample_npz = out_case_dir / f"{case_id}_surface_samples.npz"
    summary_json = out_case_dir / f"{case_id}_surface_summary.json"

    arrays: dict[str, np.ndarray] = {}
    target_meshes: dict[str, str] = {}
    summary: dict[str, dict[str, float | int | str]] = {}
    if force or not sample_npz.exists():
        for label_id, name in STRUCTURES.items():
            mesh_path = case_dir / f"{case_id}_{name}_gt_mesh.vtp"
            if not mesh_path.exists():
                raise FileNotFoundError(f"Missing structure mesh: {mesh_path}")
            points, faces = read_vtp_triangles(mesh_path)
            rng = np.random.default_rng(seed + int(case_id.replace("case", "")) * 100 + int(label_id))
            samples, normals = sample_surface(points, faces, samples_per_structure, rng)
            arrays[f"points_{label_id}"] = samples
            arrays[f"normals_{label_id}"] = normals
            summary[label_id] = {
                "structure": name,
                "mesh": str(mesh_path),
                "vertices": int(points.shape[0]),
                "faces": int(faces.shape[0]),
                "samples": int(samples.shape[0]),
            }
            target_meshes[label_id] = str(mesh_path)
        np.savez_compressed(sample_npz, **arrays)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        for label_id, name in STRUCTURES.items():
            target_meshes[label_id] = str(case_dir / f"{case_id}_{name}_gt_mesh.vtp")

    return {
        "case_id": case_id,
        "image": str(image),
        "sample_npz": str(sample_npz),
        "summary_json": str(summary_json),
        "target_meshes": target_meshes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HeartDeformNets-style MMWHS supervision from cleaned GT meshes.")
    parser.add_argument("--mesh-target-root", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--samples-per-structure", type=int, default=12000)
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.case_ids:
        case_ids = args.case_ids
    else:
        case_ids = [case_sort_key(p) for p in sorted(args.mesh_target_root.glob("case*_largest_pad2"))]
    cases = [
        build_case(
            case_id,
            args.mesh_target_root,
            args.image_dir,
            args.out_root,
            args.samples_per_structure,
            args.seed,
            args.force,
        )
        for case_id in case_ids
    ]
    manifest = {
        "description": "HeartDeformNets-style MMWHS CT supervision: GT label -> cleaned surface mesh -> sampled surface points/normals.",
        "samples_per_structure": args.samples_per_structure,
        "structures": STRUCTURES,
        "cases": cases,
    }
    manifest_path = args.out_root / "heartdeformnets_mmwhs_supervision_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path} with {len(cases)} cases")


if __name__ == "__main__":
    main()
'''

FILES[CH2 / "scripts" / "build_heartdeformnets_mesh_info.py"] = r'''from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def read_template(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(reader.GetOutput())
    tri.Update()
    poly = tri.GetOutput()
    points = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
    region_array = poly.GetPointData().GetArray("RegionId")
    if region_array is None:
        raise ValueError(f"Template is missing PointData RegionId: {path}")
    region_ids = np.rint(vtk_to_numpy(region_array)).astype(np.int64)
    raw = vtk_to_numpy(poly.GetPolys().GetData()).astype(np.int64)
    faces = []
    offset = 0
    while offset < raw.size:
        n = int(raw[offset])
        ids = raw[offset + 1 : offset + 1 + n]
        if n == 3:
            faces.append(ids)
        offset += n + 1
    return points, np.asarray(faces, dtype=np.int64), region_ids


def template_points_to_grid(points: np.ndarray) -> np.ndarray:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    if np.all(mins >= -0.05) and np.all(maxs <= 1.05):
        return (2.0 * points - 1.0).astype(np.float32)
    if np.all(mins >= -1.05) and np.all(maxs <= 1.05):
        return points.astype(np.float32)
    raise ValueError("Expected the MMWHS template in canonical [0, 1] or [-1, 1] coordinates.")


def build_edges(faces: np.ndarray) -> np.ndarray:
    edges: set[tuple[int, int]] = set()
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            a = int(a)
            b = int(b)
            if a > b:
                a, b = b, a
            edges.add((a, b))
    return np.asarray(sorted(edges), dtype=np.int64)


def select_handles_by_region(vertices: np.ndarray, region_ids: np.ndarray, handles_per_region: int) -> np.ndarray:
    selected: list[int] = []
    for region_id in sorted(np.unique(region_ids).tolist()):
        idx = np.flatnonzero(region_ids == region_id)
        points = vertices[idx]
        n_handles = min(handles_per_region, points.shape[0])
        first = int(np.argmin(np.sum((points - points.mean(axis=0, keepdims=True)) ** 2, axis=1)))
        local = [first]
        min_dist2 = np.sum((points - points[first]) ** 2, axis=1)
        for _ in range(1, n_handles):
            nxt = int(np.argmax(min_dist2))
            local.append(nxt)
            min_dist2 = np.minimum(min_dist2, np.sum((points - points[nxt]) ** 2, axis=1))
        selected.extend(idx[local].tolist())
    return np.asarray(selected, dtype=np.int64)


def compute_biharmonic_rbf_weights(vertices: np.ndarray, handle_indices: np.ndarray) -> np.ndarray:
    handles = vertices[handle_indices].astype(np.float64)
    points = vertices.astype(np.float64)
    n_handles = handles.shape[0]
    p_handles = np.concatenate([np.ones((n_handles, 1)), handles], axis=1)
    p_points = np.concatenate([np.ones((points.shape[0], 1)), points], axis=1)
    k_hh = np.linalg.norm(handles[:, None, :] - handles[None, :, :], axis=-1)
    k_vh = np.linalg.norm(points[:, None, :] - handles[None, :, :], axis=-1)
    system = np.zeros((n_handles + 4, n_handles + 4), dtype=np.float64)
    system[:n_handles, :n_handles] = k_hh + np.eye(n_handles, dtype=np.float64) * 1e-6
    system[:n_handles, n_handles:] = p_handles
    system[n_handles:, :n_handles] = p_handles.T
    rhs = np.zeros((n_handles + 4, n_handles), dtype=np.float64)
    rhs[:n_handles] = np.eye(n_handles, dtype=np.float64)
    coeff = np.linalg.solve(system, rhs)
    return (np.concatenate([k_vh, p_points], axis=1) @ coeff).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PyTorch mesh-info for HeartDeformNets-style U-Mamba training.")
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--handles-per-region", type=int, default=32)
    args = parser.parse_args()

    points, faces, region_ids = read_template(args.template)
    vertices_grid = template_points_to_grid(points)
    edges = build_edges(faces)
    handle_indices = select_handles_by_region(vertices_grid, region_ids, args.handles_per_region)
    weights = compute_biharmonic_rbf_weights(vertices_grid, handle_indices)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "template": str(args.template),
            "vertices_grid": torch.from_numpy(vertices_grid),
            "faces": torch.from_numpy(faces),
            "edges": torch.from_numpy(edges),
            "region_ids": torch.from_numpy(region_ids),
            "handle_indices": torch.from_numpy(handle_indices),
            "biharmonic_weights": torch.from_numpy(weights),
            "handles_per_region": args.handles_per_region,
        },
        args.out,
    )
    sidecar = args.out.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "template": str(args.template),
                "vertices": int(vertices_grid.shape[0]),
                "faces": int(faces.shape[0]),
                "edges": int(edges.shape[0]),
                "handles": int(handle_indices.shape[0]),
                "handles_per_region": args.handles_per_region,
                "region_ids": sorted(int(x) for x in np.unique(region_ids).tolist()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
'''

FILES[CH2 / "data" / "heartdeformnets_dataset.py"] = r'''from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset


def parse_image_shape(text: str | None) -> tuple[int, int, int] | None:
    if text is None:
        return None
    parts = text.lower().replace(",", "x").split("x")
    if len(parts) == 1:
        n = int(parts[0])
        return n, n, n
    if len(parts) != 3:
        raise ValueError(f"Invalid image shape: {text}")
    return tuple(int(x) for x in parts)


def resample_image_to_shape(image: np.ndarray, affine: np.ndarray, target_shape: tuple[int, int, int] | None):
    if target_shape is None:
        return image.astype(np.float32), affine
    source_shape = np.array(image.shape[:3], dtype=np.float64)
    target = np.array(target_shape, dtype=np.int64)
    zoom = target.astype(np.float64) / source_shape
    resampled = ndi.zoom(image, zoom=zoom, order=1).astype(np.float32)
    scale = source_shape / target.astype(np.float64)
    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] @ np.diag(scale)
    return resampled, new_affine


def physical_points_to_grid(points_xyz: np.ndarray, affine: np.ndarray, shape_xyz: tuple[int, int, int]) -> np.ndarray:
    inv_affine = np.linalg.inv(affine)
    ones = np.ones((points_xyz.shape[0], 1), dtype=np.float32)
    ijk = np.concatenate([points_xyz.astype(np.float32), ones], axis=1) @ inv_affine.T
    denom = np.maximum(np.array(shape_xyz, dtype=np.float32) - 1.0, 1.0)
    return (2.0 * ijk[:, :3] / denom - 1.0).astype(np.float32)


def physical_normals_to_grid(normals_xyz: np.ndarray, affine: np.ndarray, shape_xyz: tuple[int, int, int]) -> np.ndarray:
    inv_linear = np.linalg.inv(affine[:3, :3])
    scale = np.diag(2.0 / np.maximum(np.array(shape_xyz, dtype=np.float32) - 1.0, 1.0))
    linear = scale @ inv_linear
    out = normals_xyz.astype(np.float32) @ linear.T
    out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
    return out.astype(np.float32)


class HeartDeformNetsMMWHSDataset(Dataset):
    def __init__(
        self,
        manifest: Path,
        mesh_info: Path,
        clip_hu: tuple[float, float] = (-200.0, 700.0),
        image_shape: tuple[int, int, int] | None = None,
        case_ids: list[str] | None = None,
    ):
        self.manifest = Path(manifest)
        self.mesh_info_path = Path(mesh_info)
        self.clip_hu = clip_hu
        self.image_shape = image_shape
        spec = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.cases: list[dict[str, Any]] = spec["cases"] if isinstance(spec, dict) else spec
        if case_ids:
            wanted = set(case_ids)
            self.cases = [item for item in self.cases if str(item.get("case_id")) in wanted]
            missing = sorted(wanted - {str(item.get("case_id")) for item in self.cases})
            if missing:
                raise ValueError(f"Requested case ids were not found in manifest: {missing}")
        if not self.cases:
            raise ValueError(f"Manifest has no cases: {manifest}")
        self.mesh_info = torch.load(self.mesh_info_path, map_location="cpu")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict:
        item = self.cases[index]
        nii = nib.load(str(item["image"]))
        image_np = np.asanyarray(nii.dataobj).astype(np.float32)
        image_np = np.clip(image_np, self.clip_hu[0], self.clip_hu[1])
        image_np = (image_np - self.clip_hu[0]) / max(self.clip_hu[1] - self.clip_hu[0], 1e-6)
        image_np, image_affine = resample_image_to_shape(image_np, nii.affine.copy(), self.image_shape)
        shape_xyz = tuple(int(x) for x in image_np.shape[:3])
        image_tensor = torch.from_numpy(np.transpose(image_np, (2, 1, 0)).copy()).unsqueeze(0)

        samples = np.load(str(item["sample_npz"]))
        target_points_by_label: dict[str, torch.Tensor] = {}
        target_normals_by_label: dict[str, torch.Tensor] = {}
        for key in samples.files:
            if key.startswith("points_"):
                label_id = key.split("_", 1)[1]
                target_points_by_label[label_id] = torch.from_numpy(physical_points_to_grid(samples[key], image_affine, shape_xyz))
            elif key.startswith("normals_"):
                label_id = key.split("_", 1)[1]
                target_normals_by_label[label_id] = torch.from_numpy(physical_normals_to_grid(samples[key], image_affine, shape_xyz))

        return {
            "case_id": str(item.get("case_id", Path(item["image"]).stem)),
            "image": image_tensor,
            "image_affine": torch.from_numpy(image_affine.astype(np.float32)),
            "image_shape_xyz": torch.tensor(shape_xyz, dtype=torch.long),
            "template_vertices_grid": self.mesh_info["vertices_grid"].float(),
            "template_faces": self.mesh_info["faces"].long(),
            "template_edges": self.mesh_info["edges"].long(),
            "template_region_ids": self.mesh_info["region_ids"].long(),
            "handle_indices": self.mesh_info["handle_indices"].long(),
            "biharmonic_weights": self.mesh_info["biharmonic_weights"].float(),
            "target_points_by_label": target_points_by_label,
            "target_normals_by_label": target_normals_by_label,
        }


def collate_single(items: list[dict]) -> dict:
    if len(items) != 1:
        raise ValueError("Use batch-size 1 because target point clouds are variable dictionaries.")
    return items[0]
'''

FILES[CH2 / "models" / "heartdeformnets_umamba.py"] = r'''from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_layers import FirstOrderGraphConv, GraphResidualBlock
from .umamba_encoder import UMambaFeatureEncoder3D


@dataclass
class HeartDeformMeshInfo:
    adjacency: torch.Tensor
    handle_indices: torch.Tensor
    biharmonic_weights: torch.Tensor


def sample_feature_at_vertices(feature: torch.Tensor, vertices_grid: torch.Tensor) -> torch.Tensor:
    grid = vertices_grid.view(vertices_grid.shape[0], vertices_grid.shape[1], 1, 1, 3)
    sampled = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.squeeze(-1).squeeze(-1).transpose(1, 2).contiguous()


class HeartDeformBlock(nn.Module):
    def __init__(self, image_channels: int, vertex_channels: int, hidden_channels: int, max_step: float):
        super().__init__()
        self.input_proj = FirstOrderGraphConv(image_channels + vertex_channels + 3, hidden_channels)
        self.blocks = nn.ModuleList([GraphResidualBlock(hidden_channels) for _ in range(3)])
        self.delta = nn.Linear(hidden_channels, 3)
        self.feature_out = nn.Linear(hidden_channels, hidden_channels)
        self.max_step = max_step

    def forward(
        self,
        vertices: torch.Tensor,
        vertex_features: torch.Tensor,
        image_features: torch.Tensor,
        mesh: HeartDeformMeshInfo,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([vertices, vertex_features, image_features], dim=-1)
        x = self.input_proj(x, mesh.adjacency)
        for block in self.blocks:
            x = block(x, mesh.adjacency)
        handle_features = x[:, mesh.handle_indices]
        handle_delta = self.max_step * torch.tanh(self.delta(handle_features))
        vertex_delta = torch.einsum("nh,bhc->bnc", mesh.biharmonic_weights, handle_delta)
        return vertices + vertex_delta, self.feature_out(x), handle_delta


class HeartDeformNetsUMamba(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        encoder_channels=(32, 64, 128, 256, 320),
        hidden_channels: int = 128,
        max_step: float = 0.08,
    ):
        super().__init__()
        self.encoder = UMambaFeatureEncoder3D(in_channels=in_channels, feat=encoder_channels)
        self.initial_vertex_feature = nn.Linear(3, hidden_channels)
        self.blocks = nn.ModuleList(
            [
                HeartDeformBlock(encoder_channels[-1], hidden_channels, hidden_channels, max_step=max_step),
                HeartDeformBlock(encoder_channels[3], hidden_channels, hidden_channels, max_step=max_step),
                HeartDeformBlock(encoder_channels[1], hidden_channels, hidden_channels, max_step=max_step),
            ]
        )

    def forward(self, image: torch.Tensor, template_vertices_grid: torch.Tensor, mesh: HeartDeformMeshInfo) -> dict[str, torch.Tensor]:
        features = self.encoder(image)
        vertices = template_vertices_grid
        vertex_features = self.initial_vertex_feature(vertices)
        image_pyramid = [features["s4"], features["s3"], features["s1"]]
        outputs: dict[str, torch.Tensor] = {}
        for idx, (block, feature) in enumerate(zip(self.blocks, image_pyramid)):
            sampled = sample_feature_at_vertices(feature, vertices)
            vertices, vertex_features, handle_delta = block(vertices, vertex_features, sampled, mesh)
            outputs[f"block_{idx}"] = vertices
            outputs[f"block_{idx}_handle_delta"] = handle_delta
        return outputs
'''

FILES[CH2 / "models" / "heartdeformnets_losses.py"] = r'''from __future__ import annotations

import torch
import torch.nn.functional as F


def deterministic_limit(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if max_points <= 0 or points.shape[1] <= max_points:
        return points
    idx = torch.linspace(0, points.shape[1] - 1, max_points, device=points.device).long()
    return points[:, idx]


def chamfer_distance(pred: torch.Tensor, target: torch.Tensor, max_target_points: int) -> torch.Tensor:
    target = deterministic_limit(target, max_target_points)
    dist = torch.cdist(pred, target)
    return dist.min(dim=2).values.mean() + dist.min(dim=1).values.mean()


def face_normals(vertices: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tri = vertices[:, faces]
    normals = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1)
    normals = F.normalize(normals, dim=-1, eps=1e-8)
    centers = tri.mean(dim=2)
    return centers, normals


def region_normal_loss(
    pred: torch.Tensor,
    faces: torch.Tensor,
    face_region_ids: torch.Tensor,
    target_points: torch.Tensor,
    target_normals: torch.Tensor,
    max_target_points: int,
) -> torch.Tensor:
    if faces.numel() == 0:
        return torch.zeros((), dtype=pred.dtype, device=pred.device)
    centers, pred_normals = face_normals(pred, faces)
    target_points = deterministic_limit(target_points, max_target_points)
    target_normals = deterministic_limit(target_normals, max_target_points)
    dist = torch.cdist(centers, target_points)
    nearest = dist.argmin(dim=2)
    gathered = torch.gather(target_normals, 1, nearest.unsqueeze(-1).expand(-1, -1, 3))
    return (1.0 - torch.abs((pred_normals * gathered).sum(dim=-1))).mean()


def edge_length_loss(pred: torch.Tensor, template: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    pred_len = torch.linalg.norm(pred[:, edges[:, 0]] - pred[:, edges[:, 1]], dim=-1)
    template_len = torch.linalg.norm(template[:, edges[:, 0]] - template[:, edges[:, 1]], dim=-1)
    return F.mse_loss(pred_len, template_len)


def laplacian_loss(pred: torch.Tensor, template: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    num_nodes = pred.shape[1]
    row = torch.cat([edges[:, 0], edges[:, 1]], dim=0).to(dtype=torch.long, device=pred.device)
    col = torch.cat([edges[:, 1], edges[:, 0]], dim=0).to(dtype=torch.long, device=pred.device)
    degree = torch.zeros(num_nodes, dtype=pred.dtype, device=pred.device)
    degree.scatter_add_(0, row, torch.ones_like(row, dtype=pred.dtype))
    degree = degree.clamp_min(1.0).view(1, num_nodes, 1)
    pred_sum = torch.zeros_like(pred)
    tmpl_sum = torch.zeros_like(template)
    pred_sum.index_add_(1, row, pred[:, col])
    tmpl_sum.index_add_(1, row, template[:, col])
    return F.mse_loss(pred - pred_sum / degree, template - tmpl_sum / degree)


def build_face_region_ids(faces: torch.Tensor, region_ids: torch.Tensor) -> torch.Tensor:
    face_regions = region_ids[faces]
    same = (face_regions == face_regions[:, :1]).all(dim=1)
    out = torch.full((faces.shape[0],), -1, dtype=torch.long, device=faces.device)
    out[same] = face_regions[same, 0]
    return out


def heartdeformnets_geometric_loss(
    predictions: dict[str, torch.Tensor],
    template_vertices: torch.Tensor,
    faces: torch.Tensor,
    edges: torch.Tensor,
    region_ids: torch.Tensor,
    target_points_by_label: dict[str, torch.Tensor],
    target_normals_by_label: dict[str, torch.Tensor],
    region_label_map: dict[int, int],
    point_weight: float = 1.0,
    normal_weight: float = 0.1,
    edge_weight: float = 0.05,
    laplacian_weight: float = 0.2,
    disp_weight: float = 0.01,
    stage_decay: float = 0.5,
    max_target_points: int = 5000,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    total = torch.zeros((), dtype=template_vertices.dtype, device=template_vertices.device)
    logs: dict[str, torch.Tensor] = {}
    face_region_ids = build_face_region_ids(faces, region_ids)
    mesh_predictions = [(name, pred) for name, pred in predictions.items() if name.startswith("block_") and not name.endswith("handle_delta")]
    for idx, (name, pred) in enumerate(mesh_predictions):
        stage_weight = stage_decay ** (len(mesh_predictions) - idx - 1)
        point_losses = []
        normal_losses = []
        for region_id, label_id in sorted(region_label_map.items()):
            vertex_mask = region_ids == int(region_id)
            if not torch.any(vertex_mask):
                continue
            target_points = target_points_by_label[str(label_id)]
            point_losses.append(chamfer_distance(pred[:, vertex_mask], target_points, max_target_points))
            target_normals = target_normals_by_label.get(str(label_id))
            if target_normals is not None:
                face_mask = face_region_ids == int(region_id)
                normal_losses.append(region_normal_loss(pred, faces[face_mask], face_region_ids[face_mask], target_points, target_normals, max_target_points))
        point = torch.stack(point_losses).mean()
        normal = torch.stack(normal_losses).mean() if normal_losses else torch.zeros_like(point)
        edge = edge_length_loss(pred, template_vertices, edges)
        lap = laplacian_loss(pred, template_vertices, edges)
        disp = F.mse_loss(pred, template_vertices)
        loss = point_weight * point + normal_weight * normal + edge_weight * edge + laplacian_weight * lap + disp_weight * disp
        total = total + stage_weight * loss
        logs[f"{name}_point"] = point.detach()
        logs[f"{name}_normal"] = normal.detach()
        logs[f"{name}_edge"] = edge.detach()
        logs[f"{name}_laplacian"] = lap.detach()
        logs[f"{name}_disp"] = disp.detach()
    logs["loss"] = total.detach()
    return total, logs
'''

FILES[CH2 / "scripts" / "train_heartdeformnets_umamba.py"] = r'''from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.heartdeformnets_dataset import HeartDeformNetsMMWHSDataset, collate_single, parse_image_shape
from models.graph_layers import build_normalized_adjacency
from models.heartdeformnets_losses import heartdeformnets_geometric_loss
from models.heartdeformnets_umamba import HeartDeformMeshInfo, HeartDeformNetsUMamba


def parse_region_label_map(items: list[str]) -> dict[int, int]:
    mapping = {}
    for item in items:
        region_id, label_id = item.split(":", 1)
        mapping[int(region_id)] = int(label_id)
    return mapping


def tensor_log(logs: dict[str, torch.Tensor]) -> dict[str, float]:
    return {key: float(value.detach().cpu()) for key, value in logs.items()}


def make_loader(args, manifest: Path, case_ids: list[str] | None, shuffle: bool) -> DataLoader:
    return DataLoader(
        HeartDeformNetsMMWHSDataset(
            manifest=manifest,
            mesh_info=args.mesh_info,
            clip_hu=tuple(args.clip_hu),
            image_shape=parse_image_shape(args.image_shape),
            case_ids=case_ids,
        ),
        batch_size=1,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=collate_single,
    )


def run_batch(model, batch, device, args, region_label_map):
    image = batch["image"].unsqueeze(0).to(device=device, dtype=torch.float32)
    template = batch["template_vertices_grid"].unsqueeze(0).to(device=device, dtype=torch.float32)
    faces = batch["template_faces"].to(device=device, dtype=torch.long)
    edges = batch["template_edges"].to(device=device, dtype=torch.long)
    region_ids = batch["template_region_ids"].to(device=device, dtype=torch.long)
    adjacency = build_normalized_adjacency(template.shape[1], edges, device=device)
    mesh = HeartDeformMeshInfo(
        adjacency=adjacency,
        handle_indices=batch["handle_indices"].to(device=device, dtype=torch.long),
        biharmonic_weights=batch["biharmonic_weights"].to(device=device, dtype=torch.float32),
    )
    target_points = {k: v.unsqueeze(0).to(device=device, dtype=torch.float32) for k, v in batch["target_points_by_label"].items()}
    target_normals = {k: v.unsqueeze(0).to(device=device, dtype=torch.float32) for k, v in batch["target_normals_by_label"].items()}
    predictions = model(image, template, mesh)
    return heartdeformnets_geometric_loss(
        predictions,
        template,
        faces,
        edges,
        region_ids,
        target_points,
        target_normals,
        region_label_map,
        point_weight=args.point_weight,
        normal_weight=args.normal_weight,
        edge_weight=args.edge_weight,
        laplacian_weight=args.laplacian_weight,
        disp_weight=args.disp_weight,
        max_target_points=args.max_target_points,
    )


@torch.no_grad()
def evaluate(model, loader, device, args, region_label_map) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        _, logs = run_batch(model, batch, device, args, region_label_map)
        row = tensor_log(logs)
        for key, value in row.items():
            sums[key] = sums.get(key, 0.0) + value
        n += 1
    return {f"val_{key}": value / max(n, 1) for key, value in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HeartDeformNets-style U-Mamba mesh generator on MMWHS CT.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--mesh-info", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-step", type=float, default=0.08)
    parser.add_argument("--image-shape", default="64x64x64")
    parser.add_argument("--max-target-points", type=int, default=4000)
    parser.add_argument("--point-weight", type=float, default=1.0)
    parser.add_argument("--normal-weight", type=float, default=0.1)
    parser.add_argument("--edge-weight", type=float, default=0.05)
    parser.add_argument("--laplacian-weight", type=float, default=0.2)
    parser.add_argument("--disp-weight", type=float, default=0.01)
    parser.add_argument("--clip-hu", nargs=2, type=float, default=(-200.0, 700.0))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--case-ids", nargs="+", default=None)
    parser.add_argument("--val-case-ids", nargs="+", default=None)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--best-metric", default=None)
    parser.add_argument("--region-label-map", nargs="+", default=["1:4", "2:2", "3:3", "4:5", "5:1", "6:7", "7:6"])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    region_label_map = parse_region_label_map(args.region_label_map)
    train_loader = make_loader(args, args.manifest, args.case_ids, shuffle=not args.no_shuffle)
    val_loader = make_loader(args, args.val_manifest, args.val_case_ids, shuffle=False) if args.val_manifest else None
    best_metric_name = args.best_metric or ("val_block_2_point" if val_loader else "block_2_point")
    model = HeartDeformNetsUMamba(max_step=args.max_step).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best_metric = float("inf")
    history = []
    global_step = 0
    best_ckpt = args.out_dir / "heartdeformnets_umamba_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss, logs = run_batch(model, batch, device, args, region_label_map)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            row = {"epoch": epoch, "step": step, "global_step": global_step, "case_id": batch["case_id"], **tensor_log(logs)}
            history.append(row)
            if val_loader is None:
                metric = row[best_metric_name]
                if metric < best_metric:
                    best_metric = metric
                    torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name}, best_ckpt)
                    print(f"[saved best] {best_ckpt} {best_metric_name}={best_metric:.6f}")
            (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"epoch={epoch} step={step} global_step={global_step} case={batch['case_id']} loss={row['loss']:.6f} block_2_point={row['block_2_point']:.6f}")
            if args.max_steps and global_step >= args.max_steps:
                break

        if val_loader is not None and epoch % args.val_every == 0:
            val_row = {"epoch": epoch, "global_step": global_step, **evaluate(model, val_loader, device, args, region_label_map)}
            history.append(val_row)
            metric = val_row[best_metric_name]
            if metric < best_metric:
                best_metric = metric
                torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name}, best_ckpt)
                print(f"[saved best] {best_ckpt} {best_metric_name}={best_metric:.6f}")
            (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"epoch={epoch} validation global_step={global_step} {best_metric_name}={metric:.6f}")
        if args.max_steps and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
'''

FILES[CH2 / "README.md"] = r'''# Chapter 2：HeartDeformNets 主线 + U-Mamba 编码器替换

本目录是论文第二章心脏网格生成工程。当前主线已经重新收束为：

```text
HeartDeformNets Task1 / MMWHS whole-heart template deformation
+ U-Mamba 图像特征编码器替换
+ MMWHS 20例 CT 五折交叉验证
- CFD simulation
- 自造 fitted-template vertex-wise target
```

## 方法定位

第二章不再把分割预测结果作为最终 mesh 来源。正确路线是：

```text
CT image
-> U-Mamba image encoder
-> template/control-handle feature sampling
-> handle displacement prediction
-> biharmonic interpolation
-> patient-specific heart mesh
```

训练监督来自 ground-truth label 生成的 surface mesh / surface point cloud / normal，而不是来自预测 mask 后处理。

## 与官方 HeartDeformNets 的关系

本项目尽量保持官方 2023 HeartDeformNets 的 Task1 思路：

```text
GT label
-> 1mm resample
-> marching cubes
-> Windowed-Sinc smoothing
-> per-structure GT surface mesh / point cloud / normals
-> template mesh + control handles + biharmonic coordinates
-> geometric mesh loss
```

唯一核心改动是：

```text
官方 residual 3D CNN image encoder
-> 本项目 Chapter 1 的 U-Mamba feature encoder
```

本项目不复现 Task2 的 CFD simulation，也不输出 CFD simulation 结果。

## 当前主线文件

```text
scripts/prepare_heartdeformnets_mmwhs_supervision.py
```

从已清理的 GT surface mesh 生成官方风格训练监督：每个 case 一个 surface sample `.npz`，包含 7 个结构的点和法向。

```text
scripts/build_heartdeformnets_mesh_info.py
```

从 `mesh_chapter/templates/mmwhs_template.vtp` 构建 PyTorch mesh info：template vertices、faces、edges、RegionId、control handles、biharmonic weights。

```text
scripts/train_heartdeformnets_umamba.py
```

新的正式训练入口。保存策略固定为 best-only：只保存 `heartdeformnets_umamba_best.pt` 和 `train_history.json`。

```text
data/heartdeformnets_dataset.py
models/heartdeformnets_umamba.py
models/heartdeformnets_losses.py
```

分别负责 official-style 数据读取、HeartDeformNets-style U-Mamba 模型、geometric mesh loss。

## 保留但非主线的旧文件

```text
scripts/00_prepare_mesh_targets_from_labels.py
scripts/02_prepare_all_mesh_targets.py
scripts/03_make_5fold_manifests.py
scripts/04_evaluate_best_checkpoints.py
```

这些脚本仍然有用：用于生成 cleaned GT mesh、切分五折、评估导出。

```text
scripts/01_train_direct_template_deform.py
scripts/05_prepare_fitted_template_targets.py
mesh_chapter/11_fit_template_to_sdf_ffd.py
```

这些属于历史探索或诊断分支，不进入正式论文主线。

## 明确作废的结果

以下结果只作为调试历史，不作为正式论文结果：

```text
chapter2_outputs/direct_deform_*
chapter2_outputs/eval_direct_deform_*
chapter2_outputs/handle_biharmonic_*
chapter2_outputs/fitted_template_targets_sdf_ffd_*
```

其中 fitted-template 分支虽然满足点数/面片/RegionId 一致，但 ParaView 检查发现结构空间关系异常，因此不能作为 vertex-wise 训练监督。

## 推荐执行顺序

```bash
python U-Mamba_mesh/chapter2_heart_deform_umamba/scripts/prepare_heartdeformnets_mmwhs_supervision.py \
  --mesh-target-root chapter2_outputs/mesh_targets_all_largest_pad2 \
  --image-dir data/raw/imagesTr \
  --out-root chapter2_outputs/heartdeformnets_mmwhs_supervision \
  --samples-per-structure 12000

python U-Mamba_mesh/chapter2_heart_deform_umamba/scripts/build_heartdeformnets_mesh_info.py \
  --template mesh_chapter/templates/mmwhs_template.vtp \
  --out chapter2_outputs/heartdeformnets_mesh_info/mmwhs_task1_mesh_info_h32.pt \
  --handles-per-region 32
```

后续使用 `03_make_5fold_manifests.py` 对 supervision manifest 做五折切分，再用 `train_heartdeformnets_umamba.py` 训练。
'''

FILES[CH2 / "PROJECT_PROGRESS.md"] = r'''# Chapter 2 工程进展

## 2026-05-16：重新收束到 HeartDeformNets 主线

当前第二章已经重新定义为：

```text
HeartDeformNets limited-data reproduction / encoder replacement study
```

数据范围固定为：

```text
MMWHS labeled CT 20例
5-fold cross validation
每折 16 train / 4 val
40 unlabeled CT 仅用于定性可视化
```

方法范围固定为：

```text
保留 HeartDeformNets Task1 的模板形变、control handles、biharmonic interpolation、geometric mesh loss
只把图像编码器替换为 Chapter 1 的 U-Mamba encoder
不做 CFD simulation
```

## 已作废的探索分支

以下结果不再作为正式论文结果：

```text
direct_deform_*
eval_direct_deform_*
handle_biharmonic_*
fitted_template_targets_sdf_ffd_*
```

原因：

```text
direct vertex deformation 容易出现非解剖尖刺和折叠。
raw Chamfer 可以下降，但不足以保证结构合理。
第一版 fitted-template target 破坏 whole-heart 结构相对位置，ParaView 检查 case03 失败。
```

这些探索的价值是证明了 U-Mamba feature sampling、handle-biharmonic deformation 和训练闭环能跑通，但不能作为最终监督或结果。

## 当前保留成果

```text
chapter2_outputs/mesh_targets_all_largest_pad2
```

这是从 GT label 生成并清理过的 raw surface mesh target，后续 official-style supervision 会从这里采样 surface points / normals。

```text
mesh_chapter/templates/mmwhs_template.vtp
```

这是 MMWHS Task1 模板，是后续 HeartDeformNets-style deformation 的源模板。

## 新增主线代码

```text
scripts/prepare_heartdeformnets_mmwhs_supervision.py
```

从 cleaned GT surface mesh 生成 official-style surface point / normal supervision manifest。

```text
scripts/build_heartdeformnets_mesh_info.py
```

生成 PyTorch 可读的 template mesh info，包括 faces、edges、RegionId、control handles 和 biharmonic weights。

```text
scripts/train_heartdeformnets_umamba.py
```

正式训练入口，使用 U-Mamba encoder + HeartDeformNets-style handle deformation + geometric mesh loss。

```text
data/heartdeformnets_dataset.py
models/heartdeformnets_umamba.py
models/heartdeformnets_losses.py
```

分别实现数据读取、模型和损失。

## 当前清理状态

已按白名单清理服务器旧 fitted target 输出和缓存目录。`/RAID5` inode 仍接近满载，说明 inode 压力主要来自更大范围的数据和历史文件。后续训练必须继续遵守：

```text
只保存 best checkpoint
只保存 history / metrics
不保存每 epoch checkpoint
不复制保存 GT mesh
```

## 下一步

固定执行顺序：

```text
1. 生成 case03 和 case15 official-style supervision，检查 surface samples / normals。
2. 生成 20-case supervision manifest。
3. 构建 template mesh info。
4. 跑单病例 smoke test：forward + loss + backward。
5. 跑 case15 overfit，确认 geometric loss 下降且预测 mesh 形态正常。
6. 跑 fold0 5-epoch 小训练。
7. fold0 正常后跑 5-fold 小规模训练。
```
'''


def write_files() -> None:
    for path, content in FILES.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"wrote local: {path}")


def sync_remote() -> None:
    import paramiko

    password = os.environ["CODEX_SSH_PASSWORD"]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("172.19.64.12", username="caoyidi", password=password, timeout=20)
    sftp = client.open_sftp()
    remote_root = "/RAID5/projects/caoyidi/liqingping/U-Mamba/U-Mamba_mesh/chapter2_heart_deform_umamba"
    for path in FILES:
        rel = path.relative_to(CH2).as_posix()
        remote_path = f"{remote_root}/{rel}"
        remote_dir = str(Path(remote_path).parent).replace("\\", "/")
        client.exec_command(f"mkdir -p '{remote_dir}'")[1].channel.recv_exit_status()
        sftp.put(str(path), remote_path)
        print(f"synced remote: {remote_path}")
    sftp.close()
    client.close()


if __name__ == "__main__":
    write_files()
    if os.environ.get("CODEX_SSH_PASSWORD"):
        sync_remote()
