from __future__ import annotations

import os
import posixpath
from pathlib import Path

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
REMOTE_ROOT = f"{BASE}/U-Mamba_mesh/chapter2_heart_deform_umamba"


def connect() -> tuple[paramiko.SSHClient, paramiko.SFTPClient]:
    password = os.environ["CODEX_SSH_PASSWORD"]
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=password, timeout=20)
    return ssh, ssh.open_sftp()


def read_remote_text(sftp: paramiko.SFTPClient, remote_path: str) -> str:
    with sftp.file(remote_path, "r") as f:
        return f.read().decode("utf-8").replace("\r\n", "\n")


def write_remote_text(sftp: paramiko.SFTPClient, remote_path: str, text: str) -> None:
    remote_dir = posixpath.dirname(remote_path)
    if remote_dir:
        sftp.makedirs(remote_dir) if hasattr(sftp, "makedirs") else None
    with sftp.file(remote_path, "w") as f:
        f.write(text.replace("\r\n", "\n"))


def replace_once(text: str, old: str, new: str, *, label: str) -> str:
    if new in text:
        return text
    if old not in text:
        raise RuntimeError(f"Could not find block for {label}")
    return text.replace(old, new, 1)


OLD_ENCODER_FOOTER = '''def load_encoder_from_segmentation_checkpoint(
    encoder: UMambaFeatureEncoder3D,
    checkpoint_path: str,
    strict: bool = False,
) -> None:
    """Load matching encoder weights from a Chapter-1 segmentation checkpoint."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    encoder_state = encoder.state_dict()
    filtered = {}
    for key, value in state.items():
        clean_key = key.removeprefix("module.")
        if clean_key in encoder_state and encoder_state[clean_key].shape == value.shape:
            filtered[clean_key] = value
    missing, unexpected = encoder.load_state_dict(filtered, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(f"Checkpoint loading incomplete. missing={missing}, unexpected={unexpected}")
'''


NEW_ENCODER_FOOTER = '''def load_encoder_from_segmentation_checkpoint(
    encoder: UMambaFeatureEncoder3D,
    checkpoint_path: str,
    strict: bool = False,
) -> dict[str, object]:
    """Load matching encoder weights from a Chapter-1 segmentation checkpoint."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        state = None
        source_key = "raw"
        for candidate_key in ("model_state_dict", "model", "state_dict", "network_weights", "encoder", "net"):
            candidate = checkpoint.get(candidate_key)
            if isinstance(candidate, dict):
                state = candidate
                source_key = candidate_key
                break
        if state is None:
            state = checkpoint
    else:
        state = checkpoint
        source_key = type(checkpoint).__name__

    encoder_state = encoder.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    matched_keys: list[str] = []
    skipped_keys: list[str] = []
    for key, value in state.items():
        clean_key = key
        for prefix in ("module.", "model.", "network.", "encoder."):
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix):]
        if clean_key in encoder_state and encoder_state[clean_key].shape == value.shape:
            filtered[clean_key] = value
            matched_keys.append(clean_key)
        else:
            skipped_keys.append(key)

    load_result = encoder.load_state_dict(filtered, strict=False)
    missing_keys = list(load_result.missing_keys)
    unexpected_keys = list(load_result.unexpected_keys)
    report = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_key": source_key,
        "matched_key_count": len(matched_keys),
        "matched_keys": matched_keys,
        "skipped_key_count": len(skipped_keys),
        "skipped_keys": skipped_keys,
        "missing_key_count": len(missing_keys),
        "missing_keys": missing_keys,
        "unexpected_key_count": len(unexpected_keys),
        "unexpected_keys": unexpected_keys,
    }
    if strict and (missing_keys or unexpected_keys or not matched_keys):
        raise RuntimeError(
            "Checkpoint loading incomplete. "
            f"matched={len(matched_keys)} missing={missing_keys} unexpected={unexpected_keys}"
        )
    return report
'''


OLD_TRAIN_IMPORTS = '''from data.heartdeformnets_dataset import HeartDeformNetsMMWHSDataset, collate_single, parse_image_shape
from models.graph_layers import build_normalized_adjacency
from models.heartdeformnets_losses import heartdeformnets_geometric_loss
from models.heartdeformnets_umamba import HeartDeformMeshInfo, HeartDeformNetsUMamba
from models.local_residual_deform_head import parse_local_residual_structures
'''


NEW_TRAIN_IMPORTS = '''from data.heartdeformnets_dataset import HeartDeformNetsMMWHSDataset, collate_single, parse_image_shape
from models.graph_layers import build_normalized_adjacency
from models.heartdeformnets_losses import heartdeformnets_geometric_loss
from models.heartdeformnets_umamba import HeartDeformMeshInfo, HeartDeformNetsUMamba
from models.local_residual_deform_head import parse_local_residual_structures
from models.umamba_encoder import load_encoder_from_segmentation_checkpoint
'''


OLD_TRAIN_HELPERS = '''def evaluate(model, loader, device, args, region_label_map) -> dict[str, float]:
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
'''


NEW_TRAIN_HELPERS = '''def evaluate(model, loader, device, args, region_label_map) -> dict[str, float]:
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


def set_module_trainable(module: torch.nn.Module, trainable: bool) -> None:
    for param in module.parameters():
        param.requires_grad = trainable


def build_optimizer(model: HeartDeformNetsUMamba, lr: float, encoder_lr_scale: float) -> torch.optim.Optimizer:
    encoder_params = [param for param in model.encoder.parameters()]
    encoder_param_ids = {id(param) for param in encoder_params}
    deformation_params = [param for param in model.parameters() if id(param) not in encoder_param_ids]
    return torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr * encoder_lr_scale, "name": "encoder"},
            {"params": deformation_params, "lr": lr, "name": "deformation"},
        ],
        weight_decay=1e-5,
    )


def main() -> None:
'''


OLD_TRAIN_ARG_LR = '''    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-step", type=float, default=0.08)
'''


NEW_TRAIN_ARG_LR = '''    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1)
    parser.add_argument("--max-step", type=float, default=0.08)
'''


OLD_TRAIN_BEST_LINE = '''    parser.add_argument("--best-metric", default=None)
'''


NEW_TRAIN_BEST_LINE = '''    parser.add_argument("--best-metric", default=None)
    parser.add_argument("--init-encoder", choices=("random", "seg-pretrained"), default="random")
    parser.add_argument("--seg-checkpoint", type=Path, default=None)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=0)
'''


OLD_TRAIN_MODEL_BLOCK = '''    best_metric_name = args.best_metric or ("val_block_2_point" if val_loader else "block_2_point")
    model = HeartDeformNetsUMamba(
        max_step=args.max_step,
        enable_local_residual=args.enable_local_residual,
        local_residual_structures=args.local_residual_structures,
        local_residual_scale=args.local_residual_scale,
        local_residual_hidden_dim=args.local_residual_hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
'''


NEW_TRAIN_MODEL_BLOCK = '''    best_metric_name = args.best_metric or ("val_block_2_point" if val_loader else "block_2_point")
    model = HeartDeformNetsUMamba(
        max_step=args.max_step,
        enable_local_residual=args.enable_local_residual,
        local_residual_structures=args.local_residual_structures,
        local_residual_scale=args.local_residual_scale,
        local_residual_hidden_dim=args.local_residual_hidden_dim,
    ).to(device)
    encoder_report: dict[str, object] = {
        "init_mode": args.init_encoder,
        "checkpoint_path": None,
        "checkpoint_source_key": None,
        "matched_key_count": 0,
        "matched_keys": [],
        "skipped_key_count": 0,
        "skipped_keys": [],
        "missing_key_count": 0,
        "missing_keys": [],
        "unexpected_key_count": 0,
        "unexpected_keys": [],
        "freeze_encoder_epochs": args.freeze_encoder_epochs,
        "encoder_lr_scale": args.encoder_lr_scale,
    }
    if args.init_encoder == "seg-pretrained":
        if args.seg_checkpoint is None:
            raise ValueError("--seg-checkpoint is required when --init-encoder=seg-pretrained")
        encoder_report = load_encoder_from_segmentation_checkpoint(model.encoder, str(args.seg_checkpoint), strict=False)
        encoder_report["init_mode"] = args.init_encoder
        encoder_report["freeze_encoder_epochs"] = args.freeze_encoder_epochs
        encoder_report["encoder_lr_scale"] = args.encoder_lr_scale
        print(
            "[encoder init] "
            f"source={encoder_report['checkpoint_source_key']} "
            f"matched={encoder_report['matched_key_count']} "
            f"skipped={encoder_report['skipped_key_count']}"
        )
    (args.out_dir / "encoder_init_report.json").write_text(json.dumps(encoder_report, indent=2), encoding="utf-8")
    optimizer = build_optimizer(model, args.lr, args.encoder_lr_scale)
    best_metric = float("inf")
    history = []
    global_step = 0
    best_ckpt = args.out_dir / "heartdeformnets_umamba_best.pt"
'''


OLD_TRAIN_EPOCH_BLOCK = '''    for epoch in range(1, args.epochs + 1):
        model.train()
'''


NEW_TRAIN_EPOCH_BLOCK = '''    for epoch in range(1, args.epochs + 1):
        encoder_trainable = epoch > args.freeze_encoder_epochs
        set_module_trainable(model.encoder, encoder_trainable)
        model.train()
'''


OLD_TRAIN_ROW_BLOCK = '''            row = {
            row = {"epoch": epoch, "step": step, "global_step": global_step, "case_id": batch["case_id"], "structure_loss_weights": {REGION_NAMES[k]: v for k, v in sorted(args.structure_loss_weights_by_region.items())}, **tensor_log(logs)}
'''


NEW_TRAIN_ROW_BLOCK = '''            row = {
            row = {"epoch": epoch, "step": step, "global_step": global_step, "case_id": batch["case_id"], "encoder_trainable": encoder_trainable, "structure_loss_weights": {REGION_NAMES[k]: v for k, v in sorted(args.structure_loss_weights_by_region.items())}, **tensor_log(logs)}
'''


OLD_TRAIN_SAVE_BLOCK = '''                    torch.save(
                    torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name}, best_ckpt)
'''


NEW_TRAIN_SAVE_BLOCK = '''                    torch.save(
                    torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name, "encoder_init_report": encoder_report, "encoder_trainable": encoder_trainable}, best_ckpt)
'''


OLD_TRAIN_VAL_SAVE_BLOCK = '''                torch.save(
                torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name}, best_ckpt)
'''


NEW_TRAIN_VAL_SAVE_BLOCK = '''                torch.save(
                torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name, "encoder_init_report": encoder_report, "encoder_trainable": encoder_trainable}, best_ckpt)
'''


def patch_remote() -> None:
    ssh, sftp = connect()
    try:
        encoder_path = f"{REMOTE_ROOT}/models/umamba_encoder.py"
        train_path = f"{REMOTE_ROOT}/scripts/train_heartdeformnets_umamba.py"

        encoder_text = read_remote_text(sftp, encoder_path)
        try:
            encoder_text = replace_once(encoder_text, OLD_ENCODER_FOOTER, NEW_ENCODER_FOOTER, label="encoder loader")
        except RuntimeError:
            if NEW_ENCODER_FOOTER not in encoder_text:
                raise
        else:
            write_remote_text(sftp, encoder_path, encoder_text)
            print(f"patched remote: {encoder_path}")

        train_text = read_remote_text(sftp, train_path)
        train_text = replace_once(train_text, OLD_TRAIN_IMPORTS, NEW_TRAIN_IMPORTS, label="train imports")
        train_text = replace_once(train_text, OLD_TRAIN_HELPERS, NEW_TRAIN_HELPERS, label="train helpers")
        train_text = replace_once(train_text, OLD_TRAIN_ARG_LR, NEW_TRAIN_ARG_LR, label="train lr arg")
        train_text = replace_once(train_text, OLD_TRAIN_BEST_LINE, NEW_TRAIN_BEST_LINE, label="train best arg")
        train_text = replace_once(train_text, OLD_TRAIN_MODEL_BLOCK, NEW_TRAIN_MODEL_BLOCK, label="train model block")
        train_text = replace_once(train_text, OLD_TRAIN_EPOCH_BLOCK, NEW_TRAIN_EPOCH_BLOCK, label="train epoch block")
        train_text = train_text.replace(
            '"case_id": batch["case_id"], "structure_loss_weights":',
            '"case_id": batch["case_id"], "encoder_trainable": encoder_trainable, "structure_loss_weights":',
            1,
        )
        train_text = train_text.replace(
            'torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name}, best_ckpt)',
            'torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name, "encoder_init_report": encoder_report, "encoder_trainable": encoder_trainable}, best_ckpt)',
            1,
        )
        train_text = train_text.replace(
            'torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name}, best_ckpt)',
            'torch.save({"model": model.state_dict(), "epoch": epoch, "global_step": global_step, "best_metric": best_metric, "best_metric_name": best_metric_name, "encoder_init_report": encoder_report, "encoder_trainable": encoder_trainable}, best_ckpt)',
            1,
        )
        write_remote_text(sftp, train_path, train_text)
        print(f"patched remote: {train_path}")
    finally:
        sftp.close()
        ssh.close()


if __name__ == "__main__":
    patch_remote()
