#!/usr/bin/env python3
"""Applies the 2 Zeitz workbook fixes documented in VALIDATION_CLOSURE_REPORT.md
(2026-07-21 session) to a copy of Structural_BoM_Validation_Comparison_Format_Final.xlsx.

Fix 1: Zeitz_Parking_Comparison!U13 ("Whole-building reference area/parameters"
       for the PT option) contained a formula byte-identical to U11/U12
       (Cellular-steel option's own carbon formula, hardcoding Cellular-steel's
       34.2x17.9m bay) -- a copy-paste artifact. All 3 sibling "reference
       area/parameters" rows (5, 9, 17) are correctly blank; U13 should be too.

Fix 2: Zeitz_Parking_Comparison!U14 ("Typical structural bay total weight" for
       the PT option) applied concrete density (2400) twice
       ((AC32*2400+BP32)*2400) and extra bay-area/level factors not present in
       any of the 3 sibling formulas (rows 6, 10, 18). Rewritten to match the
       sibling pattern exactly: (concrete volumes summed * 2400) + (PT/steel
       volumes summed * 7850), /1000/4400.

Usage:
    python3 scripts/observation_mapping/fix_zeitz_workbook_contamination.py \
        <path-to-Structural_BoM_Validation_Comparison_Format_Final.xlsx> \
        <output-path>
"""
from __future__ import annotations

import sys

import openpyxl


def apply_fixes(in_path: str, out_path: str) -> None:
    wb = openpyxl.load_workbook(in_path, data_only=False)
    ws = wb["Zeitz_Parking_Comparison"]

    before_u13 = ws["U13"].value
    ws["U13"] = None

    before_u14 = ws["U14"].value
    ws["U14"] = "=((zeitz_tool!AC32+zeitz_tool!BP32)*2400+(zeitz_tool!AM32)*7850)/1000/4400"

    wb.save(out_path)

    print(f"U13: {before_u13!r} -> {ws['U13'].value!r}")
    print(f"U14: {before_u14!r} -> {ws['U14'].value!r}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(1)
    apply_fixes(sys.argv[1], sys.argv[2])
