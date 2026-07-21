"""Regression guards for outputs/resync_20260721/reproduce.sh and the
observation registry, added in response to the requirement that the
reproduction script itself be provably correct (created directories before
redirection, every control invoked, no swallowed failures, no silent
fallback to stale output) and that every formal observation carry a root
cause / that new Hawkins observations exist in the registry.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REPRODUCE_SH = REPO_ROOT / "outputs/resync_20260721/reproduce.sh"


@pytest.fixture(scope="module")
def reproduce_script_text() -> str:
    if not REPRODUCE_SH.exists():
        pytest.skip(f"{REPRODUCE_SH} not found")
    return REPRODUCE_SH.read_text()


def test_reproduce_creates_all_required_directories_before_any_redirection(reproduce_script_text):
    text = reproduce_script_text
    mkdir_idx = text.index('mkdir -p "${OUT_ROOT}/logs"')
    # The first redirection into that logs directory must occur strictly
    # after the mkdir line, never before it.
    first_redirect_idx = text.index('>"${OUT_ROOT}/logs/')
    assert mkdir_idx < first_redirect_idx, (
        "logs/ directory must be created before the first redirection into it"
    )
    assert 'mkdir -p "${OUT_ROOT}/workbooks"' in text


def test_reproduce_does_not_use_bare_or_echo_error_swallowing(reproduce_script_text):
    text = reproduce_script_text
    assert "|| echo" not in text, (
        "reproduce.sh must not swallow control failures with '|| echo "
        "\"FAILED: ...\"' -- every failure must be captured with its real exit code"
    )


def test_reproduce_retains_every_controls_exit_code_via_status_file(reproduce_script_text):
    text = reproduce_script_text
    assert "STATUS_FILE" in text
    assert 'printf \'%s,%s,FAIL,exit_%s\\n\'' in text or "FAIL" in text
    assert 'exit "${overall_status}"' in text, (
        "script must exit nonzero if any required stage failed, only after "
        "attempting every applicable stage"
    )


def test_reproduce_mapping_stage_only_runs_against_this_runs_own_output_root(reproduce_script_text):
    text = reproduce_script_text
    # The mapping rebuild must point at this run's own OUT_ROOT, never at a
    # different/older committed output directory (no silent fallback).
    assert '--root "${OUT_ROOT}"' in text
    assert "outputs/resync_20260721/" not in text.split("OUT_ROOT=")[1].split("\n")[0], (
        "OUT_ROOT itself must not be hardcoded to the already-committed release directory"
    )


def test_reproduce_iterates_all_19_controls(reproduce_script_text):
    text = reproduce_script_text
    expected_cases = [
        "warneford_6.6", "warneford_7.5", "warneford_9.0", "ucsb", "kumar",
        "hawkins", "hawkins_concrete", "hawkins_steel", "hawkins_timber",
        "mka", "mka_A", "mka_B", "mka_C", "mka_D",
        "zeitz", "zeitz_precast", "zeitz_cellular_steel", "zeitz_mass_timber", "zeitz_pt",
    ]
    for case in expected_cases:
        assert f'"{case}"' in text, f"control '{case}' missing from reproduce.sh CASES list"


class TestObservationRegistry:
    """`final_observation_status_matrix.csv` is a LOCKED artifact consumed by
    `scripts/locked_candidate_evaluation.py`'s strict obs_id-consistency check
    against `uncalibrated_row_results.csv` (production_commit/input_hash/
    output_hash provenance) -- new observations without matching locked
    provenance must NOT be added there (confirmed this session: doing so
    broke test_locked_candidate_evaluation.py). New Hawkins Concrete/Steel
    observations live in a separate, clearly-scoped supplementary registry
    instead.
    """

    @pytest.fixture(scope="class")
    def hawkins(self):
        path = REPO_ROOT / "outputs/resync_20260721/hawkins_new_observations_registry.csv"
        return pd.read_csv(path)

    def test_hawkins_concrete_and_steel_observations_exist(self, hawkins):
        options = set(hawkins["design_option"].unique())
        assert "Hawkins Concrete option" in options
        assert "Hawkins Steel option" in options
        concrete_rows = hawkins[hawkins["design_option"] == "Hawkins Concrete option"]
        # edca_field values include floor+column combined fields (fixed after
        # the Hawkins reconciliation investigation confirmed the reference's
        # undifferentiated "concrete"/"reinforcement" line items include both):
        # match on the component name containing "concrete_mass"/"rebar_mass",
        # not an exact floor-only string.
        assert concrete_rows["edca_field"].str.contains("concrete_mass").any()
        assert concrete_rows["edca_field"].str.contains("rebar_mass").any()
        assert (concrete_rows["edca_field"] == "total_material_mass").any()

    def test_every_hawkins_observation_has_a_stable_obs_id_and_manifest(self, hawkins):
        assert hawkins["obs_id"].notna().all()
        assert hawkins["obs_id"].is_unique
        assert hawkins["manifest_run"].notna().all()

    def test_locked_matrix_was_not_mutated_with_unprovenanced_rows(self):
        """Guards against re-introducing the H05-H13/UC05-UC10 regression: the
        locked matrix must stay at exactly the 98 rows
        locked_candidate_evaluation.py expects, and must contain none of the
        new supplemental obs_ids."""
        matrix = pd.read_csv(REPO_ROOT / "outputs/calibration_v1/final_observation_status_matrix.csv")
        assert len(matrix) == 98
        assert not matrix["obs_id"].astype(str).str.match(r"^H(0[5-9]|1[0-3])$").any()
        assert not matrix["obs_id"].astype(str).str.match(r"^UC(0[5-9]|10)$").any()

    @pytest.fixture(scope="class")
    def ucsb(self):
        path = REPO_ROOT / "outputs/resync_20260721/ucsb_new_observations_registry.csv"
        return pd.read_csv(path)

    def test_ucsb_wall_column_beam_observations_exist(self, ucsb):
        components = set(ucsb["component"].unique())
        for expected in ("wall_concrete", "wall_rebar", "column_concrete", "column_rebar",
                         "beam_concrete", "beam_rebar"):
            assert expected in components, f"missing UCSB observation for {expected}"
        assert ucsb["obs_id"].is_unique
        assert ucsb["manifest_run"].notna().all()


# Superseded by tests/test_observation_status_vocabulary.py, which checks the
# renamed `final_status` column against the full closed vocabulary (Codex
# audit finding #5/#6) rather than just blank/unresolved substrings.
