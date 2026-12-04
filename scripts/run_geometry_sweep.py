#!/usr/bin/env python3
"""Run a reproducible EDCA geometry/load sweep.

Each point is isolated in ``--out`` and carries a small metadata file.  That
makes the results directly consumable by ``edca_code/scripts/figures/make_height_span_plots.py``.
The source control and catalogues are never edited.

Examples
--------
Sweep column-grid spans and floor-to-floor heights for one occupancy::

    python scripts/run_geometry_sweep.py --control setup/control_files/control_file_span_sweep.yaml \
        --occupancy Office_EC --spans 6:12:1 --heights 3:5:0.5

Hold the supplied control geometry fixed and run every Eurocode occupancy
pattern across the upper storeys, retaining the baseline ground floor::

    python scripts/run_geometry_sweep.py --control setup/control_files/control_file_span_sweep.yaml \
        --all-eurocode-load-patterns --baseline-geometry --out outputs/ec_load_patterns
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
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


def safe_name(value: str) -> str:
    """Return a stable directory-name fragment for an occupancy pattern."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unnamed"


def eurocode_patterns(occupancies: pd.DataFrame) -> pd.DataFrame:
    """Return the canonical Eurocode occupancy rows, with useful validation."""
    required = {"use", "code", "sdl", "ll"}
    missing = required - set(occupancies.columns)
    if missing:
        raise ValueError(f"Occupancy table is missing required columns: {sorted(missing)}")
    patterns = occupancies[occupancies["code"].astype(str).str.upper().eq("EC")].copy()
    if patterns.empty:
        raise ValueError("No Eurocode (code=EC) occupancy patterns were found")
    if patterns["use"].duplicated().any():
        duplicates = patterns.loc[patterns["use"].duplicated(), "use"].tolist()
        raise ValueError(f"Eurocode occupancy names must be unique; duplicates: {duplicates}")
    return patterns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="Base EDCA YAML control file")
    parser.add_argument("--occupancy", help="Occupancy row to run, e.g. Office_EC")
    parser.add_argument("--spans", default="4:16:1", help="Metres: comma list or start:stop:step")
    parser.add_argument("--heights", default="3:5:0.5", help="Metres: comma list or start:stop:step")
    parser.add_argument("--live-loads", default="", help="Optional LL values in the occupancy's native unit")
    parser.add_argument(
        "--all-eurocode-load-patterns",
        action="store_true",
        help="Run every code=EC occupancy row over the pattern floors, retaining the source PROGRAM elsewhere.",
    )
    parser.add_argument(
        "--load-patterns",
        default="",
        help="Comma-separated Eurocode occupancy rows to run (e.g. Residential_EC,Office_EC).",
    )
    parser.add_argument(
        "--baseline-geometry",
        action="store_true",
        help="Do not override the source control's span or height; useful with --all-eurocode-load-patterns.",
    )
    parser.add_argument(
        "--pattern-floor-start",
        type=int,
        default=1,
        help="First floor receiving each selected load pattern (default: 1, so floor 0 remains baseline Assembly).",
    )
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
    if args.all_eurocode_load_patterns and args.load_patterns.strip():
        parser.error("--all-eurocode-load-patterns and --load-patterns cannot be used together")
    if args.occupancy and (args.all_eurocode_load_patterns or args.load_patterns.strip()):
        parser.error("--occupancy cannot be combined with a load-pattern selection")
    if args.baseline_geometry and args.live_loads.strip():
        parser.error("--baseline-geometry cannot be combined with --live-loads")
    if not (args.occupancy or args.all_eurocode_load_patterns or args.load_patterns.strip()):
        parser.error("provide --occupancy, --load-patterns, or --all-eurocode-load-patterns")

    live_loads = values(args.live_loads) if args.live_loads.strip() else [None]
    base_control = yaml.safe_load(control_path.read_text())
    if not isinstance(base_control, dict):
        raise ValueError(f"Control file must contain a YAML mapping: {control_path}")
    num_floors_base = int(base_control.get("NUM_FLOORS") or 1)
    if not 0 <= args.pattern_floor_start < num_floors_base:
        parser.error(
            f"--pattern-floor-start must be between 0 and {num_floors_base - 1} "
            f"for this {num_floors_base}-storey control"
        )
    source_occupancies = REPO / "inputs/canonical/occupancies.csv"
    occupancy_rows = pd.read_csv(source_occupancies)
    if args.baseline_geometry:
        if base_control.get("FLOOR_TO_FLOOR_HEIGHT") is None:
            raise ValueError("--baseline-geometry requires FLOOR_TO_FLOOR_HEIGHT in the source control")
        spans, heights = [None], [float(base_control["FLOOR_TO_FLOOR_HEIGHT"])]
    else:
        spans, heights = values(args.spans), values(args.heights)

    ec_patterns = eurocode_patterns(occupancy_rows)
    if args.all_eurocode_load_patterns:
        patterns = ec_patterns
    elif args.load_patterns.strip():
        requested = [v.strip() for v in args.load_patterns.split(",") if v.strip()]
        patterns = ec_patterns[ec_patterns["use"].astype(str).isin(requested)].copy()
        missing = sorted(set(requested) - set(patterns["use"].astype(str)))
        if missing:
            raise ValueError(f"Unknown or non-Eurocode load patterns: {missing}")
    else:
        if not occupancy_rows["use"].astype(str).eq(args.occupancy).any():
            raise ValueError(f"Occupancy {args.occupancy!r} is not in {source_occupancies}")
        patterns = occupancy_rows[occupancy_rows["use"].astype(str).eq(args.occupancy)].copy()

    out_root.mkdir(parents=True, exist_ok=True)
    index = []
    for (_, pattern), span, height, live_load in itertools.product(patterns.iterrows(), spans, heights, live_loads):
        occupancy = str(pattern["use"])
        if span is None:
            name = f"baseline_geometry__pattern_{safe_name(occupancy)}"
        else:
            name = point_name(span, height, live_load)
        if len(patterns) > 1 and span is not None:
            name += f"__pattern_{safe_name(occupancy)}"
        run_dir = out_root / name
        if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f"Refusing to reuse {run_dir}; choose a new --out or pass --overwrite intentionally."
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        control = dict(base_control)
        control["FLOOR_TO_FLOOR_HEIGHT"] = height
        if span is not None:
            control["SPANS"] = {"mode": "range", "min": span, "max": span, "step": 1, "sweep": False}
        # Case-study controls can pin a separate beam/slab geometry (for
        # example, the EC2 regression control pins both at 6.6 m).  That is
        # useful for its source case but defeats a user-requested grid sweep.
        if span is not None and not args.respect_one_way_irregular:
            control["ONE_WAY_IRREGULAR"] = False
        if args.all_eurocode_load_patterns or args.load_patterns.strip():
            # Keep the source programme (notably the ground-floor Assembly_EC
            # baseline), then append an upper-storey override.  Later PROGRAM
            # entries take precedence in parse_program(), so this is explicit
            # without mutating or guessing the baseline occupancy entries.
            program = list(control.get("PROGRAM") or [])
            num_floors = int(control.get("NUM_FLOORS") or 1)
            program.append({"floors": [args.pattern_floor_start, num_floors - 1], "occupancy": occupancy})
            control["PROGRAM"] = program
        control_file = run_dir / "control.generated.yaml"
        control_file.write_text(yaml.safe_dump(control, sort_keys=False))

        occupancies = occupancy_rows.copy()
        if live_load is not None:
            occupancies.loc[occupancies["use"].astype(str).eq(occupancy), "ll"] = live_load
        occupancies_file = run_dir / "occupancies.generated.csv"
        occupancies.to_csv(occupancies_file, index=False)
        metadata = {"span_m": span, "floor_to_floor_height_m": height, "live_load": live_load,
                    "occupancy": occupancy, "load_pattern": occupancy,
                    "pattern_sdl": float(pattern["sdl"]), "pattern_ll": float(pattern["ll"]),
                    "pattern_code": str(pattern["code"]), "baseline_geometry": args.baseline_geometry,
                    "pattern_floor_start": args.pattern_floor_start,
                    "base_control": str(control_path)}
        (run_dir / "_sweep_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        command = [sys.executable, "edca_code/scripts/run_edca.py", "--control", str(control_file),
                   "--systems", *SYSTEMS, "--materials", "inputs/canonical/materials.csv",
                   "--occupancies", str(occupancies_file), "--occupancy", occupancy,
                   "--summary-only", "--out", str(run_dir)]
        if span is not None:
            command.extend(["--span-min", str(span), "--span-max", str(span), "--no-sweep"])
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
    print(f"Completed {len(index)} points. Plot with: python -m edca_code.scripts.figures.make_height_span_plots --base {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
