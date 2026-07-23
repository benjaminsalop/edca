#!/usr/bin/env python3
"""Run one control/load-case/span with EDCA's stage progress logs enabled.

This is intentionally a thin wrapper: it preserves ``run_edca`` calculations
and only assembles a constrained command-line invocation for diagnosis.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edca_code.scripts import run_edca


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True)
    parser.add_argument("--occupancy", required=True)
    parser.add_argument("--span", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--systems", nargs="+", default=[
        "inputs/canonical/floor_variants.parquet",
        "inputs/canonical/beam_variants.parquet",
        "inputs/canonical/column_variants.parquet",
        "inputs/canonical/lateral_variants.parquet",
    ])
    parser.add_argument("--materials", default="inputs/canonical/materials.csv")
    parser.add_argument("--occupancies", default="inputs/canonical/occupancies.csv")
    parser.add_argument("--floor-family", action="append", default=[])
    parser.add_argument("--primary-beam-family", action="append", default=[])
    parser.add_argument("--secondary-beam-family", action="append", default=[])
    parser.add_argument("--column-family", action="append", default=[])
    args = parser.parse_args()

    argv = [
        "--control", args.control, "--occupancy", args.occupancy,
        "--span-min", str(args.span), "--span-max", str(args.span), "--no-sweep",
        "--out", args.out, "--systems", *args.systems,
        "--materials", args.materials, "--occupancies", args.occupancies,
        "--summary-only", "--no-plots",
    ]
    for option, values in (
        ("--floor-family", args.floor_family),
        ("--primary-beam-family", args.primary_beam_family),
        ("--secondary-beam-family", args.secondary_beam_family),
        ("--column-family", args.column_family),
    ):
        for value in values:
            argv.extend([option, value])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    run_edca.main(argv)


if __name__ == "__main__":
    main()
