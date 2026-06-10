import os
import posixpath
from pathlib import Path

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
BASE = "/RAID5/projects/caoyidi/liqingping/U-Mamba"
LOCAL_ROOT = Path(r"C:\Users\bbz07\Documents\Codex\2026-05-10\mmwhs-ct-1-ct-2-3")

FILES = [
    ("mesh_chapter/02_build_original_sdf.py", "mesh_chapter/02_build_original_sdf.py"),
    ("mesh_chapter/04_align_template_to_original_label.py", "mesh_chapter/04_align_template_to_original_label.py"),
    (
        "mesh_chapter/08_align_template_regions_to_original_label.py",
        "mesh_chapter/08_align_template_regions_to_original_label.py",
    ),
    ("mesh_chapter/10_check_surface_mesh_integrity.py", "mesh_chapter/10_check_surface_mesh_integrity.py"),
    ("mesh_chapter/11_fit_template_to_sdf_ffd.py", "mesh_chapter/11_fit_template_to_sdf_ffd.py"),
    (
        "chapter2_heart_deform_umamba/scripts/05_prepare_fitted_template_targets.py",
        "U-Mamba_mesh/chapter2_heart_deform_umamba/scripts/05_prepare_fitted_template_targets.py",
    ),
]


def ensure_remote_dir(sftp, remote_dir: str) -> None:
    current = ""
    for part in remote_dir.split("/"):
        if not part:
            current = "/"
            continue
        current = posixpath.join(current, part) if current != "/" else f"/{part}"
        try:
            sftp.stat(current)
        except FileNotFoundError:
            sftp.mkdir(current)


def main() -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=password, timeout=20)
    sftp = ssh.open_sftp()
    for local_rel, remote_rel in FILES:
        local_path = LOCAL_ROOT / Path(local_rel)
        remote_path = posixpath.join(BASE, remote_rel)
        ensure_remote_dir(sftp, posixpath.dirname(remote_path))
        sftp.put(str(local_path), remote_path)
        print(f"put {remote_rel}")
    sftp.close()
    ssh.close()


if __name__ == "__main__":
    main()
