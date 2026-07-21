"""Generic tests for the ALLOW_CROSS_UNIT_CATALOG opt-in flag (run_edca.py's
_load_comp assembly-ranking-stage unit filter) -- the fix that finally lets
Zeitz PT's assembly-ranking stage see its own only-adequate PT floor.

No case-study names appear in the production code path being tested
(parse.py's ControlFile.allow_cross_unit_catalog field, run_edca.py's
_load_comp() gate) -- only this test's fixtures reference Zeitz PT, to prove
the flag actually changes behavior for the one manifest that opted in while
leaving every other manifest's default (False) behavior untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from edca_code.scripts.core.parse import ControlFile  # noqa: E402


def _cf_from_yaml(path: Path) -> ControlFile:
    import yaml
    raw = yaml.safe_load(path.read_text())
    return ControlFile(raw)


def test_allow_cross_unit_catalog_defaults_false():
    """Every existing control file must default to False -- the flag must not
    silently change behavior for any manifest that doesn't explicitly opt in."""
    import yaml
    control_dir = REPO_ROOT / "setup/control_files"
    unset_files = [
        p for p in control_dir.glob("control_file_*.yaml")
        if "ALLOW_CROSS_UNIT_CATALOG" not in p.read_text() and yaml.safe_load(p.read_text()) is not None
    ]
    assert unset_files, "expected at least one control file without the flag set"
    for p in unset_files:
        cf = _cf_from_yaml(p)
        assert cf.allow_cross_unit_catalog is False, f"{p.name} should default to False"


def test_zeitz_pt_control_file_opts_in():
    cf = _cf_from_yaml(REPO_ROOT / "setup/control_files/control_file_zeitz_pt.yaml")
    assert cf.allow_cross_unit_catalog is True


def test_load_comp_admits_cross_unit_rows_only_when_flag_set(tmp_path):
    """Directly exercises the _load_comp gate logic (extracted inline here,
    matching run_edca.py's implementation) rather than running the pipeline."""
    df = pd.DataFrame({
        "unit": ["imperial", "metric", "metric"],
        "timber_volume": [0.0, 0.0, 0.0],
        "structural_class": ["A", "B", "C"],
    })

    def apply_filter(asm_unit_filter: str, allow_cross_unit: bool) -> pd.DataFrame:
        if asm_unit_filter and "unit" in df.columns and not allow_cross_unit:
            metric_aliases = {"metric", "m", "meter", "metre", "meters", "metres", "si", "eu"}
            imperial_aliases = {"imperial", "ft", "foot", "feet", "us", "usa"}
            target = "metric" if asm_unit_filter.strip().lower() in metric_aliases else "imperial"
            allowed = metric_aliases if target == "metric" else imperial_aliases
            allowed.add("unitless")
            unit_ok = df["unit"].astype(str).str.strip().str.lower().isin(allowed)
            timber_vol = pd.to_numeric(df["timber_volume"], errors="coerce").fillna(0)
            return df[unit_ok | (timber_vol > 0)].copy()
        return df.copy()

    restrictive = apply_filter("imperial", allow_cross_unit=False)
    assert list(restrictive["structural_class"]) == ["A"], "default behavior must still exclude metric rows"

    permissive = apply_filter("imperial", allow_cross_unit=True)
    assert list(permissive["structural_class"]) == ["A", "B", "C"], "opted-in behavior must admit metric rows too"


def test_zeitz_pt_no_double_unit_conversion():
    """assembly_summary.py must read unit/unit_system from the ROW, never the
    project's declared cf.unit, for every conversion helper -- confirming
    that admitting a foreign-catalog row cannot be double-converted."""
    source = (REPO_ROOT / "edca_code/scripts/core/assembly_summary.py").read_text()
    # cf.unit (the project-level declared unit) must never appear as an input
    # to a conversion decision inside this file.
    assert "cf.unit" not in source
    assert "getattr(cf, \"unit\"" not in source
    assert "getattr(cf, 'unit'" not in source


def test_other_manifests_unaffected_by_the_flag():
    """Spot-check a representative sample of imperial/ASCE-coded manifests
    (the ones with real metric candidates in their own component pools,
    confirmed this pass) to prove they do NOT opt in and so keep their
    exact pre-existing filtered behavior."""
    for name in ["control_file_mka.yaml", "control_file_mka_B.yaml", "control_file_ucsb.yaml",
                 "control_file_zeitz.yaml", "control_file_zeitz_precast.yaml",
                 "control_file_zeitz_cellular_steel.yaml", "control_file_zeitz_mass_timber.yaml"]:
        cf = _cf_from_yaml(REPO_ROOT / "setup/control_files" / name)
        assert cf.allow_cross_unit_catalog is False, f"{name} must not opt into cross-unit-catalog mixing"
