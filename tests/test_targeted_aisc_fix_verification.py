"""Verifies the actual targeted post-fix pipeline outputs
(outputs/resync_20260721/targeted_aisc_fix/{mka_B,zeitz_pt,warneford_*}/) against the
pre-fix frozen outputs (outputs/resync_20260721/raw_runs/) -- real production runs,
not synthetic scenarios (see test_aisc_max_span_catalog_defect.py for the generic
unit-level tests). Both sets used the identical CLI invocation (same control file,
systems, materials, occupancies, --no-sweep) -- the only difference is the AISC beam
eligibility fix in run_edca.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_RUNS = REPO_ROOT / "outputs/resync_20260721/raw_runs"
TARGETED = REPO_ROOT / "outputs/resync_20260721/targeted_aisc_fix"

_COMPOSITE_DECK_STEEL = "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns"


def _row(manifest_dir: Path, structural_class: str) -> pd.Series | None:
    p = manifest_dir / "summary_assemblies_ranked_mass.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, low_memory=False)
    sub = df[df["structural_class"] == structural_class]
    return sub.iloc[0] if len(sub) == 1 else None


def test_mka_design_b_steel_mass_drops_after_the_fix():
    if not (TARGETED / "mka_B").exists():
        pytest.skip("targeted_aisc_fix/mka_B not available")
    old = _row(RAW_RUNS / "mka_B", _COMPOSITE_DECK_STEEL)
    new = _row(TARGETED / "mka_B", _COMPOSITE_DECK_STEEL)
    if old is None or new is None:
        pytest.skip("expected structural_class row not found in one of the two runs")
    assert old["beam_variant"] == "aisc_w1100x548_1", "test setup check: pre-fix selection should be the heaviest AISC section"
    assert new["beam_variant"] != "aisc_w1100x548_1", "post-fix selection must no longer be forced onto the heaviest section"
    assert new["primary_beam_steel_mass_kg"] < 0.5 * old["primary_beam_steel_mass_kg"], (
        "expected a substantial (>50%) reduction in primary beam steel mass after the fix"
    )
    # Floor and column sizing must be unaffected -- the fix is scoped to beam selection only.
    assert new["floor_concrete_mass_kg"] == pytest.approx(old["floor_concrete_mass_kg"], rel=1e-6)
    assert new["column_steel_mass_kg"] == pytest.approx(old["column_steel_mass_kg"], rel=1e-6)


def test_mka_design_b_beam_length_is_unchanged_by_the_fix():
    """The fix must change section SELECTION, not the underlying demand/geometry --
    reconstructing length from mass/linear-mass should agree before and after."""
    if not (TARGETED / "mka_B").exists():
        pytest.skip("targeted_aisc_fix/mka_B not available")
    beams = pd.read_csv(REPO_ROOT / "inputs/canonical/beam_systems.csv", low_memory=False)

    def _strip_variant_suffix(variant_id: str) -> str:
        return variant_id[:-2] if variant_id.endswith("_1") else variant_id

    def _mass_per_m(beam_system_id: str) -> float:
        row = beams[beams["beam_system_id"] == _strip_variant_suffix(beam_system_id)].iloc[0]
        return row["steel_volume"] * 0.028316846592 * 7850.0

    old = _row(RAW_RUNS / "mka_B", _COMPOSITE_DECK_STEEL)
    new = _row(TARGETED / "mka_B", _COMPOSITE_DECK_STEEL)
    if old is None or new is None:
        pytest.skip("expected structural_class row not found in one of the two runs")
    old_length_m = old["primary_beam_steel_mass_kg"] / _mass_per_m(old["beam_variant"])
    new_length_m = new["primary_beam_steel_mass_kg"] / _mass_per_m(new["beam_variant"])
    assert new_length_m == pytest.approx(old_length_m, rel=0.02), (
        f"total primary beam length should be materially unchanged by the fix "
        f"(before={old_length_m:.0f}m, after={new_length_m:.0f}m) -- only the selected section should differ"
    )


def test_zeitz_pt_aisc_beam_eligibility_unlocked_and_pt_assembly_now_present():
    """Confirms both halves of the final, corrected finding in one place: the
    AISC fix genuinely unlocks steel beam eligibility for this manifest's own
    span, AND (after the separate unit-segregation fix, same pass) the PT
    structural class now appears in the final assembly output with every
    required component genuinely nonzero."""
    old_path = RAW_RUNS / "zeitz_pt/components/beam/candidates_beam.csv"
    new_path = TARGETED / "zeitz_pt/components/beam/candidates_beam.csv"
    if not (old_path.exists() and new_path.exists()):
        pytest.skip("required candidate files not available")
    old = pd.read_csv(old_path, low_memory=False)
    new = pd.read_csv(new_path, low_memory=False)
    old_aisc = old[old["system_variant"].astype(str).str.startswith("aisc_w")]
    new_aisc = new[new["system_variant"].astype(str).str.startswith("aisc_w")]
    assert int(old_aisc["pass_span"].sum()) == 0, "test setup check: pre-fix should show zero passing AISC rows"
    assert int(new_aisc["pass_span"].sum()) > 50, "expected a substantial number of AISC rows to pass after the fix"

    summary_path = TARGETED / "zeitz_pt/summary_assemblies_ranked_mass.csv"
    if not summary_path.exists():
        pytest.skip("targeted zeitz_pt summary not available")
    summary = pd.read_csv(summary_path, low_memory=False)
    pt_rows = summary[summary["structural_class"].astype(str).str.contains("PT Flat Slab", na=False)]
    assert not pt_rows.empty, "expected the PT assembly to now form after both fixes"
    row = pt_rows.iloc[0]
    assert row["floor_pt_mass_kg"] > 0
    assert row["total_material_mass_kg"] > 0


def test_mka_design_b_formal_observations_exist_and_are_not_orphaned():
    """MK08/MK09/MK10 must exist, be non-blank per the closed status
    vocabulary's blank-mass rule, and cite the targeted post-fix output."""
    path = REPO_ROOT / "outputs/resync_20260721/validation_root_causes.csv"
    if not path.exists():
        pytest.skip(f"{path} not found")
    df = pd.read_csv(path)
    mk = df[df["obs_id"].isin(["MK08", "MK09", "MK10"])]
    assert len(mk) == 3, "expected all three formal MKA Design B observations"
    scope_exempt = {"outside_declared_scope", "unsupported_structural_system"}
    blank_not_exempt = mk[mk["model_mass_t"].isna() & ~mk["final_status"].isin(scope_exempt)]
    assert blank_not_exempt.empty, f"blank model_mass_t without a scope-exempt status: {blank_not_exempt['obs_id'].tolist()}"
    # MK08/MK09 are genuinely computed from the targeted post-fix output; MK10
    # is a reference-boundary resolution (concrete topping vs full slab) that
    # is unrelated to the AISC fix and doesn't need to cite it.
    for obs_id in ["MK08", "MK09"]:
        notes = mk[mk["obs_id"] == obs_id].iloc[0]["notes"]
        assert "targeted_aisc_fix" in notes or "post-fix" in notes.lower(), (
            f"{obs_id} notes must cite the targeted post-fix output"
        )


def test_mka_design_b_component_arithmetic_matches_targeted_output():
    """MK08's steel comparison must be reconstructible from the exact
    targeted_aisc_fix/mka_B/ component masses (primary + secondary + column),
    not a stale or hand-typed number."""
    row = _row(TARGETED / "mka_B", _COMPOSITE_DECK_STEEL)
    root_causes = pd.read_csv(REPO_ROOT / "outputs/resync_20260721/validation_root_causes.csv")
    if row is None or root_causes.empty:
        pytest.skip("required data not available")
    mk08 = root_causes[root_causes["obs_id"] == "MK08"].iloc[0]
    steel_kg = row["primary_beam_steel_mass_kg"] + row["secondary_beam_steel_mass_kg"] + row["column_steel_mass_kg"]
    expected_t = steel_kg / 1000.0 / 7.0  # NUM_FLOORS=7 for MKA
    assert mk08["model_mass_t"] == pytest.approx(expected_t, rel=1e-6)
