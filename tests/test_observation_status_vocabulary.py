"""Enforces the closed observation-status vocabulary (Codex audit finding #5/#6,
commit a903570 continuation) in validation_root_causes.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT_CAUSES = REPO_ROOT / "outputs/resync_20260721/validation_root_causes.csv"

ALLOWED_STATUSES = {
    "comparable_mapped", "valid_in_band", "fixed_code_defect", "fixed_control_defect",
    "fixed_mapping_defect", "fixed_workbook_defect", "valid_model_form_residual",
    "reference_system_mismatch", "outside_declared_scope", "unsupported_structural_system",
}

SCOPE_STATUSES_ALLOWING_BLANK_MASS = {"outside_declared_scope", "unsupported_structural_system"}


@pytest.fixture(scope="module")
def df():
    if not ROOT_CAUSES.exists():
        pytest.skip(f"{ROOT_CAUSES} not found")
    return pd.read_csv(ROOT_CAUSES)


def test_every_status_is_in_the_closed_vocabulary(df):
    bad = ~df["final_status"].isin(ALLOWED_STATUSES)
    assert not bad.any(), f"disallowed statuses: {df.loc[bad, ['obs_id', 'final_status']].to_dict('records')}"


def test_no_prohibited_status_substrings_remain(df):
    prohibited = ["ambiguous", "unavailable", "not investigated", "not individually root-caused",
                  "unresolved", "remains open"]
    lowered = df["final_status"].str.lower()
    for term in prohibited:
        hit = lowered.str.contains(term, regex=False)
        assert not hit.any(), f"'{term}' found in final_status for: {df.loc[hit, 'obs_id'].tolist()}"


def test_blank_modeled_mass_only_for_scope_exempt_statuses(df):
    blank = df["model_mass_t"].isna()
    bad = blank & ~df["final_status"].isin(SCOPE_STATUSES_ALLOWING_BLANK_MASS)
    assert not bad.any(), (
        f"rows with blank modeled mass but a status that requires one: "
        f"{df.loc[bad, ['obs_id', 'final_status']].to_dict('records')}"
    )


def test_all_observations_present(df):
    # 98 original + 9 Hawkins (H05-H13) + 6 UCSB (UC05-UC10) + 30 Warneford
    # (W77-W106: Waffle Slab + Composite Deck, the 2 of 8 Warneford typologies
    # with reference data in the workbook but no prior registry rows) + 3 MKA
    # (MK08-MK10: Design B steel, deck, and concrete-boundary observations,
    # formally added so Design B is no longer an orphan decomposition)
    # supplemental observations added across sessions.
    assert len(df) == 146
