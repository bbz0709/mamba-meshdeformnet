from __future__ import annotations

import os
import posixpath
from datetime import datetime
from pathlib import Path

import paramiko


HOST = "172.19.64.12"
USER = "caoyidi"
REMOTE_DIR = "/RAID5/projects/caoyidi/liqingping/U-Mamba/chapter2_markdown_docs"
BUNDLE_TARGET = (
    "/RAID5/projects/caoyidi/liqingping/U-Mamba/"
    "U-Mamba_mesh/chapter2_heart_deform_umamba/PROJECT_PROGRESS.md"
)
LOCAL_ROOT = Path(__file__).resolve().parent


def build_bundle(markdown_files: list[Path], existing_remote_text: str) -> str:
    parts = [
        "# Chapter 2 Markdown Documentation Sync Bundle",
        "",
        f"Synced at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "This file is a bundled copy of local Chapter 2 Markdown documents.",
        "The server filesystem currently has no free inodes, so separate Markdown files cannot be created.",
        "",
        "## Previous Remote PROJECT_PROGRESS.md",
        "",
        "```markdown",
        existing_remote_text.rstrip(),
        "```",
        "",
    ]
    for local_path in markdown_files:
        text = local_path.read_text(encoding="utf-8", errors="replace")
        parts.extend(
            [
                "",
                "---",
                "",
                f"## Local File: {local_path.name}",
                "",
                text.rstrip(),
                "",
            ]
        )
    return "\n".join(parts).rstrip() + "\n"


def free_inodes(ssh: paramiko.SSHClient) -> int:
    _, stdout, _ = ssh.exec_command(f"df -i {posixpath.dirname(BUNDLE_TARGET)}")
    lines = stdout.read().decode("utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        return 0
    return int(lines[1].split()[3])


def main() -> None:
    password = os.environ["CODEX_SSH_PASSWORD"]
    markdown_files = sorted(LOCAL_ROOT.glob("*.md"))

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=password, timeout=30, banner_timeout=30, auth_timeout=30)
    try:
        sftp = ssh.open_sftp()
        try:
            inode_count = free_inodes(ssh)
            if inode_count > len(markdown_files):
                _, stdout, stderr = ssh.exec_command(f"mkdir -p {REMOTE_DIR}")
                exit_code = stdout.channel.recv_exit_status()
                if exit_code != 0:
                    raise RuntimeError(stderr.read().decode("utf-8", errors="replace"))
                sftp.stat(REMOTE_DIR)
                for local_path in markdown_files:
                    remote_path = posixpath.join(REMOTE_DIR, local_path.name)
                    sftp.put(str(local_path), remote_path)
                    print(f"uploaded {local_path.name} -> {remote_path}")
            else:
                with sftp.file(BUNDLE_TARGET, "r") as remote_file:
                    existing = remote_file.read().decode("utf-8", errors="replace")
                bundle = build_bundle(markdown_files, existing)
                with sftp.file(BUNDLE_TARGET, "w") as remote_file:
                    remote_file.write(bundle.encode("utf-8"))
                print(f"free inodes: {inode_count}")
                print(f"bundled {len(markdown_files)} markdown files -> {BUNDLE_TARGET}")
        finally:
            sftp.close()
    finally:
        ssh.close()


if __name__ == "__main__":
    main()
