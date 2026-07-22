#!/usr/bin/env python3
"""Copies every raw tabular output referenced by validation_final_results.csv /
validation_semantic_mapping.csv / validation_warneford_typology_totals.csv into
outputs/final_validation/raw_runs/, and writes a SHA-256 manifest
(outputs/final_validation/raw_evidence_manifest.csv) so a clean checkout has
committed evidence to audit every workbook/table value against.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    fr = pd.read_csv(REPO / "outputs/resync_20260721/validation_final_results.csv", low_memory=False)
    sm = pd.read_csv(REPO / "outputs/resync_20260721/validation_semantic_mapping.csv", low_memory=False)
    wt = pd.read_csv(REPO / "outputs/resync_20260721/validation_warneford_typology_totals.csv", low_memory=False)

    paths: set[str] = set()
    for df, col in [(fr, "raw_source_path"), (sm, "raw_source_path"), (wt, "raw_source_path")]:
        paths |= set(df[col].dropna().unique())
    sorted_paths = sorted(p for p in paths if isinstance(p, str) and p.strip())

    dest_root = REPO / "outputs/final_validation"
    dest_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for rel_path in sorted_paths:
        src = REPO / rel_path
        if not src.exists():
            raise FileNotFoundError(f"Referenced raw source file does not exist: {src}")
        # Preserve the full relative structure under outputs/ (raw_runs/<case>/...
        # or targeted_aisc_fix/<case>/...) so paths from the two source trees
        # never collide.
        dest = dest_root / Path(rel_path).relative_to("outputs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        sha256 = hashlib.sha256(src.read_bytes()).hexdigest()
        manifest_rows.append({
            "source_path": rel_path,
            "copied_path": str(dest.relative_to(REPO)),
            "sha256": sha256,
            "size_bytes": src.stat().st_size,
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = REPO / "outputs/final_validation/raw_evidence_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Copied {len(manifest_rows)} raw files, manifest at {manifest_path}")


if __name__ == "__main__":
    main()
