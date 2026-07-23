"""Release-integration tests for the canonical validation_final_results.csv
and the associated Warneford typology-total audit table and workbook fixes.

This is a table-integration check, not an engineering re-verification: it
asserts the canonical table's own internal rules (comparable=false for
non-comparable statuses, blank in_band for non-comparable rows, counts
recomputable from the table itself), not the underlying structural
calculations (already audited independently, per the task that produced
this pass).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FINAL_RESULTS = REPO_ROOT / "outputs/resync_20260721/validation_final_results.csv"
WARNEFORD_TOTALS = REPO_ROOT / "outputs/resync_20260721/validation_warneford_typology_totals.csv"
CELL_MAPPING = REPO_ROOT / "outputs/resync_20260721/validation_workbook_cell_mapping.csv"

NON_COMPARABLE_STATUSES = {
    "reference_system_mismatch", "outside_declared_scope", "unsupported_structural_system",
}


@pytest.fixture(scope="module")
def final_results():
    if not FINAL_RESULTS.exists():
        pytest.skip(f"{FINAL_RESULTS} not found")
    return pd.read_csv(FINAL_RESULTS)


def test_z03_in_canonical_results_with_exact_value(final_results):
    z03 = final_results[final_results["observation_id"] == "Z03"]
    assert len(z03) == 1
    row = z03.iloc[0]
    assert row["modeled_value"] == pytest.approx(463.9248060581056, rel=1e-12)
    assert row["reference_value"] == pytest.approx(370.0)
    assert row["signed_error_pct"] == pytest.approx(25.385082718406927, rel=1e-6)
    assert row["comparable"] == True  # noqa: E712
    assert row["final_status"] == "fixed_control_defect"


def test_mk08_mk09_mk10_in_canonical_results(final_results):
    mk = final_results[final_results["observation_id"].isin(["MK08", "MK09", "MK10"])]
    assert len(mk) == 3
    mk08 = mk[mk["observation_id"] == "MK08"].iloc[0]
    mk09 = mk[mk["observation_id"] == "MK09"].iloc[0]
    mk10 = mk[mk["observation_id"] == "MK10"].iloc[0]
    assert mk08["comparable"] == True and mk08["final_status"] == "valid_model_form_residual"  # noqa: E712
    assert mk09["comparable"] == True and mk09["final_status"] == "valid_in_band"  # noqa: E712
    assert mk10["comparable"] == False and mk10["final_status"] == "reference_system_mismatch"  # noqa: E712
    assert pd.isna(mk10["signed_error_pct"])


def test_ku02_is_not_ambiguous(final_results):
    ku = final_results[final_results["observation_id"].isin(["KU01", "KU02"])]
    assert len(ku) == 2
    for _, row in ku.iterrows():
        assert row["final_status"] != "ambiguous"
        assert row["comparable"] == False  # noqa: E712
        assert pd.isna(row["modeled_value"])
        assert pd.isna(row["signed_error_pct"])
        assert isinstance(row["explanation"], str) and len(row["explanation"]) > 20


def test_no_comparable_row_has_blank_modeled_or_error(final_results):
    comparable = final_results[final_results["comparable"] == True]  # noqa: E712
    blank_modeled = comparable[comparable["modeled_value"].isna()]
    blank_error = comparable[comparable["signed_error_pct"].isna()]
    assert blank_modeled.empty, f"comparable rows with blank modeled_value: {blank_modeled['observation_id'].tolist()}"
    assert blank_error.empty, f"comparable rows with blank signed_error_pct: {blank_error['observation_id'].tolist()}"


def test_non_comparable_rows_have_blank_in_band(final_results):
    non_comparable = final_results[final_results["comparable"] == False]  # noqa: E712
    assert non_comparable["in_band"].isna().all(), "in_band must be blank whenever comparable=false"


def test_no_unsupported_or_outside_scope_row_is_comparable(final_results):
    scope_exempt = final_results[final_results["final_status"].isin(NON_COMPARABLE_STATUSES)]
    assert (scope_exempt["comparable"] == False).all()  # noqa: E712


def test_reported_counts_match_recomputed_canonical_counts(final_results):
    """Simulates the recomputation the closure report claims and checks it
    actually reproduces the same numbers -- guards against the report and
    the table drifting apart in a future edit.

    2026-07-22 row-by-row repair pass added 7 rows (146->153): MK06/MK07
    reclassified under the corrected MKA Design D two-way structural class,
    new MK11 (disclosed non-comparable beam concrete), Z01 unlocked
    (fixed_code_defect), and 6 new Kumar timber/steel rows (KU04-KU09) that
    had no observation at all before this pass.

    2026-07-22 semantic-mapping-completion pass added 2 more rows (153->155):
    UC01/UC02 (UCSB floor concrete/rebar), never formally tracked before --
    investigating a workbook-regeneration gap found the reference workbook's
    raw-dump cell (UCSB_tool!AC2) disagreed with every historical EDCA run of
    the same assembly by exactly 2x. Both comparable=True but in_band=False
    (+76.4%/-76.6%) -- added to the count of comparable rows, not in_band.

    2026-07-22 UCSB scope-audit pass added 1 more row (155->156): UC10
    (beam_rebar, previously anticipated in validation_semantic_mapping.csv
    but never populated in this canonical table). Same pass also remapped
    UC01/UC02/UC09 from the beamless 'CIP PT Flat Slab Floor, RC Columns' to
    the source-evidenced beamed 'CIP PT Flat Slab Floor, RC Primary Beams,
    RC Columns' assembly (the reference building has separate beam concrete
    per direct source-workbook inspection), and added UC11 (floor_pt_tendon,
    comparable=False, informational only -- not counted here). Net effect on
    these totals: +1 row, comparable count unchanged (UC09 was already
    comparable=True before the remap; UC10 is newly comparable=True; UC11 is
    comparable=False so does not add to the comparable count), in_band count
    unchanged (none of UC01/UC02/UC09/UC10 are in_band, before or after)."""
    total = len(final_results)
    comparable = final_results[final_results["comparable"] == True]  # noqa: E712
    in_band = comparable[comparable["in_band"] == True]  # noqa: E712
    assert total == 156
    assert len(comparable) == 129
    assert len(in_band) == 59


def test_all_warneford_typology_totals_reconcile():
    if not WARNEFORD_TOTALS.exists():
        pytest.skip(f"{WARNEFORD_TOTALS} not found")
    df = pd.read_csv(WARNEFORD_TOTALS)
    assert len(df) == 24, "expected 8 typologies x 3 spans"
    reconciled = df[df["final_status"] == "reconciled"]
    not_reconciled = df[~df["final_status"].isin(["reconciled", "unsupported_structural_system"])]
    assert not_reconciled.empty, f"typology totals that don't reconcile or have an explicit non-comparable status: {not_reconciled[['span_case','typology','final_status']].to_dict('records')}"
    for _, row in reconciled.iterrows():
        assert abs(row["component_sum"] - row["reported_total"]) <= 0.01, (
            f"{row['span_case']}/{row['typology']}: component_sum {row['component_sum']} != reported_total {row['reported_total']}"
        )


def test_every_required_workbook_cell_has_numeric_cached_value():
    import openpyxl
    workbooks_dir = REPO_ROOT / "outputs/resync_20260721/workbooks"
    checks = [
        ("Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx", "Zeitz_Parking_Comparison", "U14"),
        ("Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx", "MKA_CISC_Comparison", "U20"),
        ("Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx", "MKA_CISC_Comparison", "U23"),
        ("Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx", "MKA_CISC_Comparison", "U27"),
        ("Warneford_Comparison_Regenerated_REGEN.xlsx", "6.6x6.6", "T18"),
        ("Warneford_Comparison_Regenerated_REGEN.xlsx", "6.6x7.5", "T36"),
        ("Warneford_Comparison_Regenerated_REGEN.xlsx", "6.6x9.0", "T36"),
    ]
    for wb_name, sheet, cell in checks:
        p = workbooks_dir / wb_name
        if not p.exists():
            pytest.skip(f"{p} not found")
        wb = openpyxl.load_workbook(p, data_only=True)
        v = wb[sheet][cell].value
        assert isinstance(v, (int, float)), f"{wb_name}!{sheet}!{cell} is not numeric under data_only=True: {v!r}"


def test_every_modeled_workbook_cell_has_provenance_release_pass():
    if not CELL_MAPPING.exists():
        pytest.skip(f"{CELL_MAPPING} not found")
    df = pd.read_csv(CELL_MAPPING)
    wrote_value = df["value_or_formula"].notna() & (df["value_or_formula"].astype(str).str.strip() != "")
    is_placeholder = df["semantic_category"].astype(str).str.contains("not_yet_regenerated", na=False)
    is_metadata_clear = df["semantic_category"].astype(str).str.contains("metadata_row_cleared", na=False)
    needs_provenance = wrote_value & ~is_placeholder & ~is_metadata_clear
    missing = df[needs_provenance & (df["raw_source_file"].isna() | (df["raw_source_file"].astype(str).str.strip() == ""))]
    assert missing.empty, f"modeled cells without provenance: {missing[['workbook','destination_cell']].to_dict('records')}"


def test_no_stale_z03_unavailable_row_remains():
    path = REPO_ROOT / "outputs/resync_20260721/validation_resolved_mapping.csv"
    if not path.exists():
        pytest.skip(f"{path} not found")
    df = pd.read_csv(path, low_memory=False)
    z03 = df[df["obs_id"] == "Z03"].iloc[0]
    assert z03["resolution"] != "unavailable"
    assert z03["model_mass_t"] == pytest.approx(463.9248060581056, rel=1e-9)
