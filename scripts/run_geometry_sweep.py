#!/usr/bin/env python3
"""Run a reproducible EDCA geometry/load sweep.

Each point is isolated in ``--out`` and carries a small metadata file.  That
makes the results directly consumable by ``figures/make_height_span_plots.py``.
The source control and catalogues are never edited.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
SYSTEMS = [
    "inputs/canonical/floor_variants.parquet",
    "inputs/canonical/beam_variants.parquet",
    "inputs/canonical/column_variants.parquet",
    "inputs/canonical/lateral_variants.parquet",
]


def values(spec: str) -> list[float]:
    """Parse ``6,7,8`` or inclusive ``6:12:1`` notation."""
    if ":" not in spec:
        return [float(v) for v in spec.split(",") if v.strip()]
    start, stop, step = (float(v) for v in spec.split(":"))
    if step <= 0 or stop < start:
        raise ValueError(f"Invalid range {spec!r}; use start:stop:positive-step")
    out: list[float] = []
    value = start
    while value <= stop + 1e-9:
        out.append(round(value, 6))
        value += step
    return out


def point_name(span: float, height: float, live_load: float | None) -> str:
    name = f"span_{span:g}m__height_{height:g}m"
    return name if live_load is None else f"{name}__ll_{live_load:g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="Base EDCA YAML control file")
    parser.add_argument("--occupancy", required=True, help="Occupancy row to run, e.g. Office_EC")
    parser.add_argument("--spans", default="4:16:1", help="Metres: comma list or start:stop:step")
    parser.add_argument("--heights", default="3:5:0.5", help="Metres: comma list or start:stop:step")
    parser.add_argument("--live-loads", default="", help="Optional LL values in the occupancy's native unit")
    parser.add_argument("--out", default="outputs/geometry_sweep", help="Sweep output root")
    parser.add_argument("--keep-going", action="store_true", help="Continue after a failed point")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing point directory")
    parser.add_argument(
        "--respect-one-way-irregular",
        action="store_true",
        help="Retain a base control's ONE_WAY_IRREGULAR geometry override. By default, a requested span governs the sweep.",
    )
    parser.add_argument("--run-codechecks", action="store_true")
    args = parser.parse_args()

    control_path = (REPO / args.control).resolve() if not Path(args.control).is_absolute() else Path(args.control)
    out_root = (REPO / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    spans, heights = values(args.spans), values(args.heights)
    live_loads = values(args.live_loads) if args.live_loads.strip() else [None]
    base_control = yaml.safe_load(control_path.read_text())
    source_occupancies = REPO / "inputs/canonical/occupancies.csv"
    occupancy_rows = pd.read_csv(source_occupancies)
    if not occupancy_rows["use"].astype(str).eq(args.occupancy).any():
        raise ValueError(f"Occupancy {args.occupancy!r} is not in {source_occupancies}")

    out_root.mkdir(parents=True, exist_ok=True)
    index = []
    for span, height, live_load in itertools.product(spans, heights, live_loads):
        name = point_name(span, height, live_load)
        run_dir = out_root / name
        if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f"Refusing to reuse {run_dir}; choose a new --out or pass --overwrite intentionally."
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        control = dict(base_control)
        control["FLOOR_TO_FLOOR_HEIGHT"] = height
        control["SPANS"] = {"mode": "range", "min": span, "max": span, "step": 1, "sweep": False}
        # Case-study controls can pin a separate beam/slab geometry (for
        # example, the EC2 regression control pins both at 6.6 m).  That is
        # useful for its source case but defeats a user-requested grid sweep.
        if not args.respect_one_way_irregular:
            control["ONE_WAY_IRREGULAR"] = False
        control_file = run_dir / "control.generated.yaml"
        control_file.write_text(yaml.safe_dump(control, sort_keys=False))

        occupancies = occupancy_rows.copy()
        if live_load is not None:
            occupancies.loc[occupancies["use"].astype(str).eq(args.occupancy), "ll"] = live_load
        occupancies_file = run_dir / "occupancies.generated.csv"
        occupancies.to_csv(occupancies_file, index=False)
        metadata = {"span_m": span, "floor_to_floor_height_m": height, "live_load": live_load,
                    "occupancy": args.occupancy, "base_control": str(control_path)}
        (run_dir / "_sweep_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        command = [sys.executable, "edca_code/scripts/run_edca.py", "--control", str(control_file),
                   "--systems", *SYSTEMS, "--materials", "inputs/canonical/materials.csv",
                   "--occupancies", str(occupancies_file), "--occupancy", args.occupancy,
                   "--span-min", str(span), "--span-max", str(span), "--no-sweep",
                   "--summary-only", "--out", str(run_dir)]
        if args.run_codechecks:
            command.append("--run-codechecks")
        print("[run]", name)
        # Calling the file directly places ``edca_code/scripts`` rather than
        # the repository root on sys.path, so retain the normal repo-local
        # import convention used by the manifest runner.
        pythonpath = os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        result = subprocess.run(command, cwd=REPO, env={**os.environ, "PYTHONPATH": pythonpath})
        metadata["exit_code"] = result.returncode
        (run_dir / "_sweep_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        index.append({**metadata, "run_dir": str(run_dir)})
        if result.returncode and not args.keep_going:
            pd.DataFrame(index).to_csv(out_root / "sweep_index.csv", index=False)
            return result.returncode
    pd.DataFrame(index).to_csv(out_root / "sweep_index.csv", index=False)
    print(f"Completed {len(index)} points. Plot with: python figures/make_height_span_plots.py --base {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
