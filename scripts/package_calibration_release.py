#!/usr/bin/env python3
"""Build a deterministic, explicitly packaged Calibration V1.1 release."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

PROVENANCE_ROLES = {
    "dirty_historical_generation": {
        "commit": "20d09af840e53659fcf1dd281abf8cd869b2c692",
        "label": "documented V1 raw-output generation commit; not cleanly reverified",
    },
    "raw_pipeline_repair": {
        "commit": "32f2f7cab67ec0c1cc639bbd63810dc68ff3d02b",
        "label": "committed working-state repair and purged catalogue corruption",
    },
    "repaired_release_build": {
        "commit": "87ba17d21e934e3e676e3d19ec3c6adc5d64e076",
        "label": "deterministic downstream release/build commit",
    },
}


def run(cmd: list[str], *, cwd: Path = REPO) -> str:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=True).stdout.strip()


def require_clean_worktree() -> None:
    if run(["git", "status", "--porcelain"]):
        raise SystemExit(
            "Refusing to package from a dirty checkout. Commit or stash unrelated changes, "
            "then rerun from a clean worktree."
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_role_summary(staging: Path) -> None:
    lines = [
        "# EDCA Calibration V1.1 Provenance Roles",
        "",
        "| Role | Commit | Meaning |",
        "|---|---|---|",
    ]
    for role, meta in PROVENANCE_ROLES.items():
        lines.append(f"| `{role}` | `{meta['commit']}` | {meta['label']} |")
    lines.extend(
        [
            "",
            "This package was produced by `scripts/package_calibration_release.py` from a clean checkout.",
            "The tarball, not the ignored staging directory under `outputs/`, is the release artifact.",
            "",
        ]
    )
    (staging / "PROVENANCE_ROLES.md").write_text("\n".join(lines))


def write_manifest(staging: Path, archive_name: str) -> None:
    output_hashes = {
        str(path.relative_to(staging)): sha256_file(path)
        for path in sorted(staging.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "package_schema": "edca.calibration_release.v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "archive_name": archive_name,
        "build_commit": run(["git", "rev-parse", "HEAD"]),
        "worktree_clean": True,
        "python": sys.version,
        "platform": platform.platform(),
        "provenance_roles": PROVENANCE_ROLES,
        "output_hashes_sha256": output_hashes,
    }
    (staging / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def deterministic_tar(source: Path, archive: Path) -> None:
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        for path in sorted(source.rglob("*")):
            arcname = Path(source.name) / path.relative_to(source)
            info = tf.gettarinfo(str(path), arcname=str(arcname))
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            if path.is_file():
                with path.open("rb") as fh:
                    tf.addfile(info, fh)
            else:
                tf.addfile(info)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", default="outputs/calibration_v1_reproducible_package")
    parser.add_argument("--archive", default="release_artifacts/calibration_v1_reproducible.tar.gz")
    parser.add_argument("--skip-clean-check", action="store_true", help="For tests only.")
    args = parser.parse_args()

    if not args.skip_clean_check:
        require_clean_worktree()

    staging = REPO / args.staging_dir
    archive = REPO / args.archive
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [sys.executable, "scripts/build_calibration_v1.py", "--out", str(staging.relative_to(REPO))],
        cwd=REPO,
        check=True,
    )
    write_role_summary(staging)
    write_manifest(staging, archive.name)
    deterministic_tar(staging, archive)

    digest = sha256_file(archive)
    (archive.with_suffix(archive.suffix + ".sha256")).write_text(f"{digest}  {archive.name}\n")
    print(f"Wrote {archive}")
    print(f"SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
