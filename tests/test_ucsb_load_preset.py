"""Regression guard for the UCSB occupancy/load-preset fix (2026-07-22).

Prior state: control_file_ucsb.yaml set PROGRAM/PROGRAM_DEFAULT to
`residential` with no citation tying that choice to the UCSB source. The
authoritative design live load for this building is ~100 psf -- the
`residential` selection (ASCE 7-22 Table 4.3-1, 40 psf) silently understated
it by 2.5x. `Assembly_ASCE` (ASCE 7-22 Assembly typical, 100 psf; see
inputs/source/presets/loads/occupancies.csv) is the closest existing
ASCE-family occupancy preset to that load.

Note on provenance: neither `inputs/reference_workbooks/UCSB_Comparison_populated.xlsx`
nor any committed audit output records a numeric live-load value for this
building -- the workbook's own `UCSB_Project_Assumptions` sheet labels the
program "Residential" but carries no psf figure. The 100 psf figure is
asserted directly by the user as the authoritative design value (from
material outside this repository); this test pins the control file to the
closest ASCE occupancy preset that matches it and prevents silent regression
back to the unsupported `residential`/40 psf selection.

This test exercises the real `ControlFile` + `build_load_context` path (not
just a string match on the YAML) so a regression that changes the resolved
kPa values -- not just the occupancy label -- is also caught.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from edca_code.scripts.core.parse import ControlFile
from edca_code.scripts.core.loads import build_load_context

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTROL_FILE = REPO_ROOT / "setup/control_files/control_file_ucsb.yaml"
OCCUPANCIES_SOURCE = REPO_ROOT / "inputs/source/presets/loads/occupancies.csv"
OCCUPANCIES_CANONICAL = REPO_ROOT / "inputs/canonical/occupancies.csv"

_PSF_TO_KPA = 0.047880
_RESIDENTIAL_LIKE = {"residential", "residential_asce", "residential_ec", "office", "office_asce"}


def test_ucsb_occupancy_preset_is_not_residential_or_office_default():
    cf = ControlFile.from_path(CONTROL_FILE)
    assert cf.program_default.strip().lower() not in _RESIDENTIAL_LIKE, (
        f"UCSB PROGRAM_DEFAULT={cf.program_default!r} resolves to a ~40-50 psf "
        "occupancy, understating the ~100 psf authoritative design live load."
    )
    for floor, occ in cf.program.items():
        assert occ.strip().lower() not in _RESIDENTIAL_LIKE, (
            f"UCSB PROGRAM floor {floor} occupancy={occ!r} resolves to a ~40-50 psf "
            "occupancy, understating the ~100 psf authoritative design live load."
        )


def test_assembly_asce_preset_is_100_psf_in_both_source_and_canonical_occupancy_tables():
    for path in (OCCUPANCIES_SOURCE, OCCUPANCIES_CANONICAL):
        df = pd.read_csv(path)
        row = df[df["use"] == "Assembly_ASCE"].iloc[0]
        assert float(row["ll"]) == pytest.approx(100.0), f"{path} Assembly_ASCE ll changed"
        assert float(row["sdl"]) == pytest.approx(20.0), f"{path} Assembly_ASCE sdl changed"


def test_ucsb_resolved_load_context_is_100_psf_live_20_psf_sdl():
    cf = ControlFile.from_path(CONTROL_FILE)
    required_loads, floors_by_case, loads_df = build_load_context(cf, OCCUPANCIES_SOURCE)

    expected_ll_kpa = 100.0 * _PSF_TO_KPA
    expected_sdl_kpa = 20.0 * _PSF_TO_KPA

    assert loads_df["characteristic_ll"].max() == pytest.approx(expected_ll_kpa, rel=1e-3)
    assert loads_df["characteristic_sdl"].max() == pytest.approx(expected_sdl_kpa, rel=1e-3)
    assert required_loads["max_characteristic_ll"] == pytest.approx(expected_ll_kpa, rel=1e-3)
    assert required_loads["max_characteristic_sdl"] == pytest.approx(expected_sdl_kpa, rel=1e-3)
    assert required_loads["max_ll"] == pytest.approx(expected_ll_kpa, rel=1e-3)
    assert required_loads["max_sdl"] == pytest.approx(expected_sdl_kpa, rel=1e-3)
    assert required_loads["max_factored_ll"] == pytest.approx(1.6 * expected_ll_kpa, rel=1e-3)
    assert required_loads["max_factored_sdl"] == pytest.approx(1.2 * expected_sdl_kpa, rel=1e-3)

    resolved_occupancies = set(loads_df["occupancy"].unique())
    assert resolved_occupancies == {"Assembly_ASCE"}, (
        f"Expected every UCSB floor to resolve to Assembly_ASCE, got {resolved_occupancies}"
    )
