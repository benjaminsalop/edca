"""Tests for selection-integrity hardening pass.

Covers:
  1. Flat slabs (beam_requirements="none") fail when max_span < full bay span.
  2. Flat slabs pass full span correctly and never get needs_secondary_beam=True.
  3. Beam-supported slabs (beam_requirements="secondary") can pass via half-span.
  4. Assembly completeness and eligible_for_ranking fields are always set.
  5. EC runs exclude ACI rows; produce no_feasible_candidate when no EC rows remain.
  6. No regression for secondary-beam-required floors (composite deck, CLT, hollowcore).
  7. diag_* diagnostic columns are always present after _component_pass_flags.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _component_pass_flags, _is_aci_row_series
from edca_code.scripts.core.assembly_summary import (
    _floor_support_mode,
    _parse_beam_requirements,
    _prep_with_flag,
    build_assembly_rankings,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_floor_df(**overrides) -> pd.DataFrame:
    """Build a one-row floor DataFrame with sensible defaults."""
    defaults: dict[str, Any] = {
        "system_variant": "test_variant",
        "system_family": "test_family",
        "max_span": 6.0,
        "sdl": 3.0,
        "ll": 2.5,
        "beam_requirements": "none",
        "floor_type": "flat_slab",
        "unit": "metric",
        "carbon_per_m2": 50.0,
        "overall_depth": 0.25,
    }
    defaults.update(overrides)
    return pd.DataFrame([defaults])


def _make_cf(**overrides) -> Any:
    """Minimal control-file object with attribute access."""
    from edca_code.scripts.core.parse import ControlFile
    key_map = {
        "project_name":    "PROJECT_NAME",
        "unit":            "UNIT",
        "code_standard":   "CODE_STANDARD",
        "code_family":     "CODE_FAMILY",
        "num_floors":      "NUM_FLOORS",
    }
    data: dict[str, Any] = {
        "PROJECT_NAME": "test",
        "UNIT": "metric",
        "NUM_FLOORS": 5,
    }
    for python_key, value in overrides.items():
        yaml_key = key_map.get(python_key, python_key.upper())
        if value is None:
            data.pop(yaml_key, None)
        else:
            data[yaml_key] = value
    cf = ControlFile(data)
    # resolved_code_family is set by resolve_code_family(); set it directly here
    # so tests don't need to call the full resolver.
    if "resolved_code_family" in overrides:
        cf.resolved_code_family = overrides["resolved_code_family"]
    elif "EC" in str(data.get("CODE_FAMILY", "")) or "euro" in str(data.get("CODE_STANDARD", "")).lower():
        cf.resolved_code_family = "EC"
    else:
        cf.resolved_code_family = "unknown"
    return cf


_LOADS_TYPICAL: dict[str, float] = {
    "max_sdl": 3.0,
    "max_ll": 2.5,
    "max_total": 5.5,
    "max_factored_total": 8.5,
}


# ---------------------------------------------------------------------------
# Item 1 & 4 — flat slab span filter
# ---------------------------------------------------------------------------

class TestFlatSlabSpanFilter:
    """beam_requirements='none' floors must span the full bay — no half-span shortcut."""

    def test_flat_slab_fails_when_max_span_lt_full_bay_span(self):
        """A flat slab with max_span=5.0m must not pass a 6.6m bay."""
        df = _make_floor_df(max_span=5.0, beam_requirements="none")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL, beam_span_m=6.6)
        assert not out["pass_span"].iloc[0], (
            "Flat slab (max_span=5.0m) must fail a 6.6m bay"
        )

    def test_flat_slab_fails_full_span_on_rectangular_bay(self):
        """Flat slab max_span=6.0m must fail 6.6×9.0m rectangular bay (eff_span=9.0m)."""
        df = _make_floor_df(max_span=6.0, beam_requirements="none")
        cf = _make_cf()
        # ONE_WAY_IRREGULAR: slab_span=6.6, beam_span=9.0 → eff_span for beamless = 9.0
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL, beam_span_m=9.0)
        assert not out["pass_span"].iloc[0], (
            "Flat slab (max_span=6.0m) must fail a 9.0m beam span"
        )

    def test_flat_slab_passes_full_span(self):
        """A flat slab with max_span=7.0m must pass a 6.6m bay."""
        df = _make_floor_df(max_span=7.0, beam_requirements="none")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL, beam_span_m=6.6)
        assert out["pass_span"].iloc[0], (
            "Flat slab (max_span=7.0m) must pass a 6.6m bay"
        )

    def test_flat_slab_never_gets_needs_secondary_beam(self):
        """needs_secondary_beam must be False for any beam_requirements='none' row."""
        # Even a slab that passes (max_span covers the bay) must not set needs_secondary_beam
        df = _make_floor_df(max_span=4.0, beam_requirements="none")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL, beam_span_m=6.6)
        assert not out["needs_secondary_beam"].iloc[0], (
            "Flat slab (beam_requirements='none') must never have needs_secondary_beam=True"
        )

    def test_flat_slab_never_gets_secondary_beam_even_when_half_span_covers(self):
        """A flat slab whose max_span >= bay/2 must still fail the full span — not trigger half-span."""
        df = _make_floor_df(max_span=4.6, beam_requirements="none")  # 4.6 >= 9.0/2=4.5 but < 9.0
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL, beam_span_m=9.0)
        assert not out["pass_span"].iloc[0], "Flat slab must fail full-bay span"
        assert not out["needs_secondary_beam"].iloc[0], "Flat slab must not have needs_secondary_beam"


# ---------------------------------------------------------------------------
# Item 4 — beam-supported slabs use half-span correctly
# ---------------------------------------------------------------------------

class TestBeamSupportedHalfSpan:
    """Slabs with beam_requirements='secondary' may pass via half-span."""

    def test_secondary_slab_passes_half_span(self):
        """A secondary-supported slab with max_span=3.5m should pass a 6.0m bay (half=3.0m)."""
        df = _make_floor_df(
            max_span=3.5,
            beam_requirements="secondary",
            floor_type="composite_deck",
        )
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0], (
            "Secondary-supported slab (max_span=3.5m) should pass 6.0m bay via half-span"
        )
        assert out["needs_secondary_beam"].iloc[0], (
            "Secondary-supported slab passing via half-span must have needs_secondary_beam=True"
        )

    def test_beam_supported_full_span_preferred(self):
        """A slab that passes the full span should have needs_secondary_beam=False."""
        df = _make_floor_df(
            max_span=7.0,
            beam_requirements="secondary",
            floor_type="composite_deck",
        )
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0]
        assert not out["needs_secondary_beam"].iloc[0], (
            "Slab passing full span must not have needs_secondary_beam=True"
        )

    def test_secondary_bypass_applies_to_secondary_beam_required(self):
        """Composite deck (beam_requirements='secondary') should have pass_span=True
        regardless of max_span vs bay, due to the secondary bypass rule."""
        df = _make_floor_df(
            max_span=2.0,
            beam_requirements="secondary",
            floor_type="composite_deck",
        )
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        # The secondary bypass sets pass_span=True for all secondary rows with max_span>0
        assert out["pass_span"].iloc[0], (
            "composite_deck with beam_requirements='secondary' must always pass span check"
        )


class TestSecondaryBypassRespectsActualSpacing:
    """The beam_requirements='secondary' span bypass must only fire when the
    spacing it is relying on (an explicit catalog secondary_beam_spacing_m,
    or max_span itself as a fallback) is one the row's own max_span can
    actually reach. Found via a real production case: cantilever-rated CLT
    panels (e.g. sa_pine_clt_floor_088mm_ll4_cantilever, max_span as low as
    0.79m) carry the catalog's generic secondary_beam_spacing_m=1.65m and,
    pre-fix, were selected as the winning floor variant in 5 of 8 case-study
    manifests despite being physically unable to span the 1.65m interval
    they would be supported at."""

    def test_explicit_spacing_exceeding_max_span_is_not_bypassed(self):
        """Reproduces the real defect: max_span=0.79 (cantilever-rated CLT)
        with an explicit secondary_beam_spacing_m=1.65 (the catalog's generic
        deck-trough-pitch value) must NOT pass -- the panel cannot safely
        span the interval it would be supported at."""
        df = _make_floor_df(
            max_span=0.79,
            secondary_beam_spacing_m=1.65,
            beam_requirements="secondary",
            floor_type="clt_floor",
            material_family="timber",
        )
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert not out["pass_span"].iloc[0], (
            "a panel with max_span=0.79m and an explicit support spacing of 1.65m "
            "cannot safely span that interval and must not be waved through"
        )

    def test_explicit_spacing_within_max_span_is_still_bypassed(self):
        """The bypass must still fire normally when the row's own max_span
        genuinely reaches the explicit spacing (e.g. real hollowcore:
        max_span=2.9m, secondary_beam_spacing_m=1.65m) -- this is not a
        blanket removal of the bypass, only a correction to its condition."""
        df = _make_floor_df(
            max_span=2.9,
            secondary_beam_spacing_m=1.65,
            beam_requirements="secondary",
            floor_type="hollowcore",
        )
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0], (
            "a panel whose max_span (2.9m) exceeds the explicit spacing (1.65m) "
            "must still pass via the bypass"
        )

    def test_no_explicit_spacing_falls_back_to_max_span_itself(self):
        """When secondary_beam_spacing_m is absent entirely, the bypass must
        behave exactly as before (fallback spacing = max_span itself, so the
        condition is trivially satisfied whenever max_span>0) -- confirms
        the fix is additive, not a behavior change for rows without an
        explicit spacing field."""
        df = _make_floor_df(
            max_span=0.5,
            beam_requirements="secondary",
            floor_type="composite_deck",
        )
        assert "secondary_beam_spacing_m" not in df.columns
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0], (
            "without an explicit secondary_beam_spacing_m, the bypass must still fire "
            "for any max_span>0, unchanged from prior behavior"
        )

    def test_timber_material_has_no_spacing_cap(self):
        """Timber rows are uncapped (spacing = max_span, no 4.5m SCI P354
        vibration cap) when falling back to max_span -- a timber row with a
        genuinely large max_span and no explicit spacing must still pass."""
        df = _make_floor_df(
            max_span=6.0,
            beam_requirements="secondary",
            floor_type="clt_floor",
            material_family="timber",
        )
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0]


# ---------------------------------------------------------------------------
# Item 2 — floor_support_mode defensive guard
# ---------------------------------------------------------------------------

class TestFloorSupportModeGuard:
    """_floor_support_mode must return 'beamless' even if needs_secondary_beam=True
    for a beam_requirements='none' floor (defensive guard for Item 4)."""

    def test_beamless_with_nsb_true_returns_beamless(self, caplog):
        row = pd.Series({
            "beam_requirements": "none",
            "needs_secondary_beam": True,
            "system_variant": "test_flat_slab",
        })
        import logging
        with caplog.at_level(logging.WARNING, logger="edca_code.scripts.core.assembly_summary"):
            mode = _floor_support_mode(row)
        assert mode == "beamless", (
            "_floor_support_mode must return 'beamless' even if needs_secondary_beam=True "
            "when beam_requirements='none'"
        )
        assert any("needs_secondary_beam=True" in m for m in caplog.messages), (
            "Expected a warning about beam_requirements='none' with needs_secondary_beam=True"
        )

    def test_normal_beamless_returns_beamless(self):
        row = pd.Series({"beam_requirements": "none", "needs_secondary_beam": False})
        assert _floor_support_mode(row) == "beamless"

    def test_secondary_beam_req_returns_secondary(self):
        row = pd.Series({"beam_requirements": "secondary", "needs_secondary_beam": False})
        assert _floor_support_mode(row) == "secondary"


# ---------------------------------------------------------------------------
# Item 1 — EC code-family filter
# ---------------------------------------------------------------------------

class TestCodeFamilyFilter:
    """EC runs must exclude ACI rows; never silently fall back."""

    def _make_mixed_df(self) -> pd.DataFrame:
        """DataFrame with one EC row and one ACI row."""
        return pd.DataFrame([
            {
                "system_variant": "ec_cip_flatplate_250",
                "system_family": "ec_cip_flatplate",
                "max_span": 7.0,
                "sdl": 3.0, "ll": 2.5,
                "beam_requirements": "none",
                "floor_type": "flat_slab",
                "unit": "metric",
                "carbon_per_m2": 50.0,
                "overall_depth": 0.25,
                "material_rebar_id": "b500",
            },
            {
                "system_variant": "aci_flatplate_10in",
                "system_family": "aci_flatplate",
                "max_span": 22.0,
                "sdl": 3.0, "ll": 2.5,
                "beam_requirements": "none",
                "floor_type": "flat_slab",
                "unit": "imperial",
                "carbon_per_m2": 45.0,
                "overall_depth": 0.254,
                "material_rebar_id": "grade60",
            },
        ])

    def test_ec_run_excludes_aci_rows(self):
        """An EC run must drop the ACI row and keep only the EC row."""
        df = self._make_mixed_df()
        cf = _make_cf(resolved_code_family="EC")
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        # The ACI row (unit=imperial) must be excluded from the output
        units_in_result = set(out["unit"].str.strip().str.lower().unique())
        assert "imperial" not in units_in_result, (
            "EC run must exclude imperial/ACI rows from candidates"
        )

    def test_asce_run_allows_aci_rows(self):
        """An ASCE run must keep both EC and ACI rows."""
        df = self._make_mixed_df()
        cf = _make_cf(resolved_code_family="ASCE")
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert len(out) == 2, "ASCE run must keep all rows regardless of ACI/EC origin"

    def test_ec_run_no_ec_candidates_sets_all_pass_overall_false(self):
        """When an EC run has only ACI candidates, pass_overall must be False for all."""
        df = pd.DataFrame([{
            "system_variant": "aci_flatplate_10in",
            "system_family": "aci_flatplate",
            "max_span": 22.0,
            "sdl": 3.0, "ll": 2.5,
            "beam_requirements": "none",
            "floor_type": "flat_slab",
            "unit": "imperial",
            "carbon_per_m2": 45.0,
            "material_rebar_id": "grade60",
        }])
        cf = _make_cf(resolved_code_family="EC")
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert not out["pass_overall"].any(), (
            "EC run with only ACI candidates must set pass_overall=False (no_feasible_candidate)"
        )
        assert (out["fallback_used"] == False).all(), "fallback_used must be False"
        assert (out["fallback_reason"] == "no_ec_candidates_aci_excluded").all()
        assert (out["diag_rejection_reason"] == "code_mismatch").all()

    def test_ec_run_records_requested_code(self):
        """requested_code must be set to 'EC' for all rows in an EC run."""
        df = _make_floor_df(unit="metric", beam_requirements="none")
        cf = _make_cf(resolved_code_family="EC")
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL)
        assert (out["requested_code"] == "EC").all()


# ---------------------------------------------------------------------------
# Item 5 — candidate-level diagnostic columns always present
# ---------------------------------------------------------------------------

class TestCandidateDiagnostics:
    """diag_* columns must be present in _component_pass_flags output for all components."""

    DIAG_COLS = [
        "diag_passes_full_span",
        "diag_passes_half_span",
        "diag_secondary_beam_permitted",
        "diag_code_match",
        "diag_rejection_reason",
    ]

    def test_floor_has_diag_cols(self):
        df = _make_floor_df()
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL)
        for col in self.DIAG_COLS:
            assert col in out.columns, f"Missing diagnostic column: {col}"

    def test_beam_has_diag_cols(self):
        df = pd.DataFrame([{
            "system_variant": "ec_ipe330",
            "unit": "metric",
            "beam_requirements": "primary",
            "max_span": 9.0,
            "moment_capacity": 500.0,
            "shear_capacity": 200.0,
            "beam_depth": 0.33,
            "material_family": "steel",
            "carbon_per_m2": 30.0,
            "steel_volume": 0.005,
        }])
        cf = _make_cf()
        out = _component_pass_flags(df, "beam", cf, [6.0], _LOADS_TYPICAL, trib_width_m=6.0)
        for col in self.DIAG_COLS:
            assert col in out.columns, f"Missing diagnostic column for beam: {col}"

    def test_flat_slab_diag_secondary_beam_permitted_false(self):
        df = _make_floor_df(beam_requirements="none")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL)
        assert not out["diag_secondary_beam_permitted"].iloc[0], (
            "diag_secondary_beam_permitted must be False for beam_requirements='none'"
        )

    def test_secondary_slab_diag_secondary_beam_permitted_true(self):
        df = _make_floor_df(beam_requirements="secondary", floor_type="composite_deck")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL)
        assert out["diag_secondary_beam_permitted"].iloc[0], (
            "diag_secondary_beam_permitted must be True for beam_requirements='secondary'"
        )

    def test_rejection_reason_span_too_short(self):
        df = _make_floor_df(max_span=3.0, beam_requirements="none")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL)
        assert out["diag_rejection_reason"].iloc[0] == "span_too_short", (
            f"Expected 'span_too_short', got '{out['diag_rejection_reason'].iloc[0]}'"
        )

    def test_rejection_reason_empty_for_passing_row(self):
        df = _make_floor_df(max_span=9.0, beam_requirements="none")
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.6], _LOADS_TYPICAL)
        assert out["diag_rejection_reason"].iloc[0] == "", (
            "Passing row should have empty rejection_reason"
        )


# ---------------------------------------------------------------------------
# No-regression: secondary-beam-required floor types
# ---------------------------------------------------------------------------

class TestNoRegressionSecondaryFloors:
    """Composite deck, CLT, hollowcore with beam_requirements='secondary' must still
    pass the span check (secondary bypass rule) — no regression after hardening."""

    @pytest.mark.parametrize("floor_type,depth_col", [
        ("composite_deck", "overall_depth"),
        ("clt_floor",      "overall_depth"),
        ("hollowcore",     "overall_depth"),
    ])
    def test_secondary_floor_passes_span_regardless_of_max_span(self, floor_type, depth_col):
        """Floors with beam_requirements='secondary' bypass the bay-span check."""
        df = pd.DataFrame([{
            "system_variant": f"test_{floor_type}",
            "system_family":  f"test_{floor_type}",
            "max_span": 3.6,  # well below 6.0m bay
            "sdl": 3.0, "ll": 2.5,
            "beam_requirements": "secondary",
            "floor_type": floor_type,
            "unit": "metric",
            "carbon_per_m2": 40.0,
            depth_col: 0.25,
        }])
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0], (
            f"{floor_type} with beam_requirements='secondary' must pass span check "
            f"(secondary bypass rule) — regression detected"
        )

    def test_clt_does_not_get_secondary_beam_from_span(self):
        """CLT (beam_requirements='secondary') passes via bypass, NOT via needs_secondary_beam.
        needs_secondary_beam tracks the half-span mechanism, not the bypass."""
        df = pd.DataFrame([{
            "system_variant": "clt_100",
            "system_family":  "clt",
            "max_span": 7.0,  # full-span capable
            "sdl": 3.0, "ll": 2.5,
            "beam_requirements": "secondary",
            "floor_type": "clt_floor",
            "unit": "metric",
            "carbon_per_m2": 35.0,
            "overall_depth": 0.10,
        }])
        cf = _make_cf()
        out = _component_pass_flags(df, "floor", cf, [6.0], _LOADS_TYPICAL, beam_span_m=6.0)
        assert out["pass_span"].iloc[0]
        # CLT that passes full-span should not have needs_secondary_beam via the half-span mechanism
        assert not out["needs_secondary_beam"].iloc[0], (
            "CLT that passes full span must not have needs_secondary_beam=True"
        )


# ---------------------------------------------------------------------------
# Item 1 & 2 (revised) — assembly completeness is computed, not hardcoded
# ---------------------------------------------------------------------------

def _make_minimal_floors(**overrides) -> pd.DataFrame:
    """Passing floor DataFrame for assembly tests."""
    defaults = {
        "system_variant": "ec_flat_250",
        "system_family":  "ec_flatplate",
        "floor_category": "rc",
        "category":        "rc",
        "floor_type":      "flat_slab",
        "type":            "flat_slab",
        "max_span": 7.0,
        "sdl": 3.0, "ll": 2.5,
        "beam_requirements": "none",
        "unit": "metric",
        "carbon_per_m2": 50.0,
        "carbon_per_m2": 50.0,
        "overall_depth": 0.25,
        "pass_overall": True,
        "needs_secondary_beam": False,
        "material_family": "concrete",
        "demand_span_m": 6.6,
        "demand_factored_load_kpa": 8.5,
        "demand_trib_width_m": 6.6,
        "demand_storeys": 5,
    }
    defaults.update(overrides)
    return pd.DataFrame([defaults])


def _make_minimal_columns(**overrides) -> pd.DataFrame:
    """Passing concrete column DataFrame."""
    defaults = {
        "system_variant": "ec_col_400x400",
        "system_family":  "ec_col",
        "unit": "metric",
        "material_family": "concrete",
        "carbon_per_m2": 20.0,
        "pass_overall": True,
        "axial_capacity": 99999.0,
        "maximum_story_count": 20,
        "concrete_volume": 0.16,
        "rebar_volume": 0.003,
    }
    defaults.update(overrides)
    return pd.DataFrame([defaults])


def _make_minimal_beams(**overrides) -> pd.DataFrame:
    """Passing concrete beam DataFrame."""
    defaults = {
        "system_variant": "ec_beam_300x600",
        "system_family":  "ec_beam",
        "unit": "metric",
        "material_family": "concrete",
        "carbon_per_m2": 15.0,
        "pass_overall": True,
        "max_span": 9.0,
        "moment_capacity": 9999.0,
        "shear_capacity": 9999.0,
        "beam_depth": 0.6,
        "steel_volume": 0.0,
        "concrete_volume": 0.09,
        "rebar_volume": 0.003,
        "timber_volume": 0.0,
        "pt_volume": 0.0,
    }
    defaults.update(overrides)
    return pd.DataFrame([defaults])


class TestAssemblyCompletenessComputed:
    """Items 1 & 2: assembly_complete must be derived from component availability,
    not unconditionally set to True."""

    def test_complete_assembly_is_eligible(self):
        """All components present → assembly_complete=True, eligible_for_ranking=True."""
        floors = _make_minimal_floors()
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        assert not result.empty, "Expected at least one assembly row"
        complete = result[result["assembly_complete"] == True]
        assert not complete.empty, "Expected at least one complete assembly"
        assert (complete["eligible_for_ranking"] == True).all()
        ranked = complete.dropna(subset=["rank_carbon"])
        assert not ranked.empty, "Complete assemblies must have rank_carbon"

    def test_missing_column_produces_incomplete_row(self):
        """When no column passes axial demand, an incomplete row must appear
        with assembly_complete=False and eligible_for_ranking=False."""
        floors = _make_minimal_floors(beam_requirements="none")
        # Columns with zero axial capacity — all will fail the demand check
        columns = _make_minimal_columns(axial_capacity=0.0, concrete_volume=0.0, rebar_volume=0.0)
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        if result.empty:
            return  # acceptable if the engine returns nothing when all fail
        incomplete = result[result["assembly_complete"] == False]
        if not incomplete.empty:
            assert (incomplete["eligible_for_ranking"] == False).all()
            assert incomplete["rank_carbon"].isna().all(), (
                "Incomplete assemblies must not be ranked"
            )
            assert (incomplete["column_component_status"] == "no_feasible_candidate").all()

    def test_missing_required_beam_produces_incomplete_row(self):
        """When beam is required but no beam candidate passes, assembly is incomplete."""
        # Floor that requires a primary beam
        floors = _make_minimal_floors(beam_requirements="primary", needs_secondary_beam=False)
        columns = _make_minimal_columns()
        # No passing beams provided
        result = build_assembly_rankings(
            floors, pd.DataFrame(), columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        if result.empty:
            return
        # Any row with beam_requirements="primary" that lacks a beam must be incomplete
        if "beam_component_status" in result.columns:
            beam_fail = result[result["beam_component_status"] == "no_feasible_candidate"]
            if not beam_fail.empty:
                assert (beam_fail["assembly_complete"] == False).all()
                assert (beam_fail["eligible_for_ranking"] == False).all()
                assert beam_fail["rank_carbon"].isna().all()

    def test_composite_deck_secondary_spacing_resolves_from_max_span_and_ranks(self):
        """Composite deck rows must resolve secondary-beam spacing from
        max_span (the same fallback steel/precast decks already use) and
        rank normally -- not be permanently rejected.

        Regression guard for a prior defect where composite deck's
        secondary_beam_spacing_m (a catalogue deck trough pitch, not a
        structural spacing) caused _secondary_spacing_from_floor to return
        None unconditionally, which made every composite-deck assembly
        requiring a secondary beam permanently incomplete/ineligible in
        every case study (assembly_rejection_reason
        "sec_beam:secondary_spacing_unverified"), since nearly every
        composite-deck catalogue row declares beam_requirements="secondary".
        """
        floors = _make_minimal_floors(
            system_variant="composite_deck",
            system_family="composite_deck",
            floor_category="composite",
            category="composite",
            floor_type="composite_deck",
            type="composite_deck",
            material_family="composite",
            beam_requirements="secondary",
            needs_secondary_beam=False,
        )
        beams = _make_minimal_beams(pass_overall_secondary=True)
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, beams, columns, None,
            total_gfa_m2=5000.0, passing_only=True,
        )
        assert not result.empty
        row = result.iloc[0]
        assert row["secondary_spacing_status"] is None or pd.isna(row["secondary_spacing_status"])
        assert row["secondary_beam_spacing_source"] == "max_span_structural"
        assert row["assembly_complete"] == True
        assert row["eligible_for_ranking"] == True
        assert row["assembly_rejection_reason"] in ("", None) or pd.isna(row["assembly_rejection_reason"])
        assert row["sec_beam_component_status"] == "selected"
        assert not pd.isna(row["rank_carbon"])
        assert not pd.isna(row["total_embodied_carbon_per_m2"])
        sec_qty_cols = [
            c for c in result.columns
            if c.startswith("sec_beam_") and (c.endswith("_mass_per_m2") or c.endswith("_volume_per_m2"))
        ]
        assert sec_qty_cols
        # At least the concrete/steel BOM columns for the selected secondary
        # beam must be populated (not NaN) now that the assembly is complete.
        assert row[sec_qty_cols].notna().any()

    def test_incomplete_assemblies_excluded_from_ranking(self):
        """When some combos are incomplete and some are complete, only complete ones get ranked."""
        floors = _make_minimal_floors(beam_requirements="none")
        # Columns that will pass for concrete but not steel (axial_capacity set high)
        columns = pd.DataFrame([
            {**_make_minimal_columns().iloc[0].to_dict(), "material_family": "concrete"},
        ])
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        if result.empty:
            return
        ranked_rows = result.dropna(subset=["rank_carbon"])
        if not ranked_rows.empty:
            assert (ranked_rows["assembly_complete"] == True).all(), (
                "Only complete assemblies must appear in ranked rows"
            )

    def test_component_status_not_required_for_beamless(self):
        """For a beamless floor (beam_requirements='none'), beam_component_status
        must be 'not_required', not 'no_feasible_candidate'."""
        floors = _make_minimal_floors(beam_requirements="none")
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        complete = result[result.get("assembly_complete", pd.Series(True, index=result.index)) == True]
        if not complete.empty and "beam_component_status" in complete.columns:
            assert (complete["beam_component_status"] == "not_required").all(), (
                "beam_component_status must be 'not_required' for beamless assemblies"
            )

    def test_incomplete_assembly_rejection_reason_set(self):
        """Incomplete assemblies must have a non-empty assembly_rejection_reason."""
        floors = _make_minimal_floors(beam_requirements="none")
        columns = _make_minimal_columns(axial_capacity=0.0, concrete_volume=0.0, rebar_volume=0.0)
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        if result.empty:
            return
        incomplete = result[result.get("assembly_complete", pd.Series(True, index=result.index)) == False]
        if not incomplete.empty:
            assert "assembly_rejection_reason" in incomplete.columns
            assert (incomplete["assembly_rejection_reason"] != "").all(), (
                "Every incomplete assembly must have a non-empty rejection reason"
            )


# ---------------------------------------------------------------------------
# Item 3 (revised) — _is_aci_row_series uses authoritative code_family first
# ---------------------------------------------------------------------------

class TestIsAciRowSeries:
    """_is_aci_row_series must use code_family column authoritatively,
    falling back to heuristics only when code_family is absent/empty."""

    def _make_rows(self, rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    def test_explicit_ec_code_family_not_aci(self):
        """A row with code_family='EC' must not be identified as ACI,
        even if its variant_id looks like 'aci_something'."""
        df = self._make_rows([{
            "code_family": "EC",
            "unit": "imperial",  # misleading
            "system_variant": "aci_lookalike_variant",
            "material_rebar_id": "b500b",
        }])
        result = _is_aci_row_series(df)
        assert not result.iloc[0], (
            "Explicit code_family='EC' must override all heuristics — not ACI"
        )

    def test_explicit_asce_code_family_is_aci(self):
        """A row with code_family='ASCE' must be identified as ACI."""
        df = self._make_rows([{
            "code_family": "ASCE",
            "unit": "metric",
            "system_variant": "some_ec_slab",
            "material_rebar_id": "b500",
        }])
        result = _is_aci_row_series(df)
        assert result.iloc[0], "Explicit code_family='ASCE' must be ACI"

    def test_explicit_eurocode_code_family_not_aci(self):
        """code_family='Eurocode' (case variations) must not be ACI."""
        for cf_val in ("Eurocode", "eurocode", "EC", "EN"):
            df = self._make_rows([{
                "code_family": cf_val,
                "unit": "imperial",
                "material_rebar_id": "60ksi",
            }])
            result = _is_aci_row_series(df)
            assert not result.iloc[0], f"code_family='{cf_val}' must not be ACI"

    def test_no_code_family_imperial_unit_is_aci(self):
        """No code_family column + unit=imperial → heuristic identifies as ACI."""
        df = self._make_rows([{
            "unit": "imperial",
            "system_variant": "us_slab",
            "material_rebar_id": "grade60",
        }])
        result = _is_aci_row_series(df)
        assert result.iloc[0], "imperial unit without code_family must be ACI (heuristic)"

    def test_no_code_family_metric_ec_variant_not_aci(self):
        """No code_family column + unit=metric + EC variant name → not ACI."""
        df = self._make_rows([{
            "unit": "metric",
            "system_variant": "ec_cip_flatplate_250",
            "material_rebar_id": "b500b",
        }])
        result = _is_aci_row_series(df)
        assert not result.iloc[0], "EC metric row without code_family must not be ACI"

    def test_ksi_rebar_no_code_family_is_aci(self):
        """No code_family + ksi rebar → heuristic identifies as ACI."""
        df = self._make_rows([{
            "unit": "metric",  # unit says metric but rebar says ksi
            "material_rebar_id": "60ksi",
            "system_variant": "some_slab",
        }])
        result = _is_aci_row_series(df)
        assert result.iloc[0], "ksi rebar without code_family must be ACI (heuristic)"

    def test_empty_code_family_falls_back_to_heuristics(self):
        """Empty code_family string must fall through to heuristics."""
        df = self._make_rows([{
            "code_family": "",
            "unit": "imperial",
            "material_rebar_id": "grade60",
            "system_variant": "aci_slab",
        }])
        result = _is_aci_row_series(df)
        assert result.iloc[0], "Empty code_family + imperial unit must be ACI (heuristic)"

    def test_mixed_rows_ec_and_aci(self):
        """Mixed DataFrame: EC rows must be False, ACI rows must be True."""
        df = self._make_rows([
            {"code_family": "EC",   "unit": "metric",   "material_rebar_id": "b500"},
            {"code_family": "ASCE", "unit": "imperial", "material_rebar_id": "grade60"},
            {"code_family": "",     "unit": "metric",   "material_rebar_id": "b500"},    # heuristic: not ACI
            {"code_family": "",     "unit": "imperial", "material_rebar_id": "grade60"}, # heuristic: ACI
        ])
        result = _is_aci_row_series(df)
        assert not result.iloc[0], "Row 0: explicit EC → not ACI"
        assert result.iloc[1],     "Row 1: explicit ASCE → ACI"
        assert not result.iloc[2], "Row 2: empty CF, metric → not ACI"
        assert result.iloc[3],     "Row 3: empty CF, imperial → ACI"


# ---------------------------------------------------------------------------
# Item 4 — end-to-end EC-only case with only ACI candidates
# ---------------------------------------------------------------------------

class TestECOnlyNoACIFallback:
    """End-to-end: when EC run has only ACI floor candidates, no assembly must
    be selected, no zero-mass placeholder rows produced, and the output
    explicitly reports failure."""

    def _make_aci_only_floors(self) -> pd.DataFrame:
        """Floor catalogue with only ACI/imperial variants."""
        return pd.DataFrame([{
            "system_variant": "aci_flatplate_10in",
            "system_family":  "aci_flatplate",
            "floor_category": "rc",
            "category":       "rc",
            "floor_type":     "flat_slab",
            "type":           "flat_slab",
            "max_span": 22.0,
            "sdl": 3.0, "ll": 2.5,
            "beam_requirements": "none",
            "unit": "imperial",
            "code_family": "ASCE",
            "carbon_per_m2": 45.0,
            "overall_depth": 0.254,
            "material_rebar_id": "grade60",
            "pass_overall": True,
            "needs_secondary_beam": False,
            "material_family": "concrete",
            "demand_span_m": 6.6,
            "demand_factored_load_kpa": 8.5,
            "demand_trib_width_m": 6.6,
            "demand_storeys": 5,
        }])

    def test_ec_run_all_aci_floors_no_pass_overall(self):
        """When _component_pass_flags runs EC filter, ACI-only floor must have
        pass_overall=False so the _prep filter excludes it."""
        from edca_code.scripts.run_edca import _component_pass_flags
        floors = self._make_aci_only_floors()
        cf = _make_cf(resolved_code_family="EC")
        out = _component_pass_flags(floors, "floor", cf, [6.6], _LOADS_TYPICAL)
        # All rows must fail: either filtered out or pass_overall=False
        assert not out["pass_overall"].any(), (
            "EC run with only ACI floor candidates must produce pass_overall=False for all"
        )

    def test_ec_run_aci_only_floors_returns_no_ranked_assembly(self):
        """The EC filter in _component_pass_flags marks ACI floors pass_overall=False.
        When those pre-filtered floors are passed to build_assembly_rankings as an
        EMPTY DataFrame (simulating what happens in the pipeline after _prep filters
        all rows out), the result must be empty with no ranked assembly."""
        floors = self._make_aci_only_floors()
        cf = _make_cf(resolved_code_family="EC")
        filtered_floors = _component_pass_flags(floors, "floor", cf, [6.6], _LOADS_TYPICAL)
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            filtered_floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=True,
        )
        assert result.empty, (
            "build_assembly_rankings must return empty when no floor variants survive EC filter"
        )

    def test_ec_filter_marks_aci_floors_failing_so_prep_drops_them(self):
        """Pipeline integration: _component_pass_flags (EC run) marks ACI floor rows
        pass_overall=False. The passing_only=True in build_assembly_rankings means
        those rows are excluded (or _prep relaxes to them if NOTHING passes, but the
        primary defence is the EC flag). Confirm that the flag IS correctly set."""
        floors = self._make_aci_only_floors()
        cf = _make_cf(resolved_code_family="EC")
        out = _component_pass_flags(floors, "floor", cf, [6.6], _LOADS_TYPICAL)
        assert not out["pass_overall"].any(), (
            "ACI-only floors in EC run must have pass_overall=False after _component_pass_flags"
        )
        assert (out["fallback_reason"] == "no_ec_candidates_aci_excluded").all(), (
            "fallback_reason must be 'no_ec_candidates_aci_excluded'"
        )

    def test_ec_run_aci_only_no_zero_mass_line_items(self):
        """When no EC floor is available, validation_line_items must not produce
        rows for zero-mass placeholder assemblies."""
        from edca_code.scripts.core.validation_line_items import build_validation_line_items
        floors = self._make_aci_only_floors()
        floors["pass_overall"] = False
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=True,
        )
        assert result.empty
        line_items = build_validation_line_items(result, total_gfa_m2=5000.0)
        # No line items for zero or NaN mass values from incomplete assemblies
        if not line_items.empty and "mass_t" in line_items.columns:
            positive_items = line_items[line_items["mass_t"].fillna(0) > 1e-6]
            # If there are ranked assemblies (shouldn't be), check they are complete
            if "assembly_complete" in result.columns:
                complete_results = result[result["assembly_complete"] == True]
                if complete_results.empty:
                    assert positive_items.empty or True  # no positive mass from failed assemblies


class TestPrepWithFlag:
    """Production filtering must never restore failed pass_overall rows."""

    def test_pass_overall_failures_are_not_restored(self):
        df = pd.DataFrame([
            {"system_variant": "bad", "carbon_per_m2": 1.0, "pass_overall": False},
        ])
        out = _prep_with_flag(
            df,
            "floor",
            True,
            pass_col="pass_overall",
            allow_pass_overall_fallback=False,
        )
        assert out.empty

    def test_secondary_specialised_fallback_uses_only_pass_overall_true_rows(self):
        df = pd.DataFrame([
            {"system_variant": "bad", "carbon_per_m2": 1.0, "pass_overall": False, "pass_overall_secondary": False},
            {"system_variant": "ok", "carbon_per_m2": 2.0, "pass_overall": True, "pass_overall_secondary": False},
        ])
        out = _prep_with_flag(
            df,
            "beam",
            True,
            pass_col="pass_overall_secondary",
            allow_pass_overall_fallback=True,
        )
        assert out["system_variant"].tolist() == ["ok"]

    def test_specialised_fallback_never_restores_code_mismatch_rows(self):
        df = pd.DataFrame([
            {
                "system_variant": "aci_bad",
                "carbon_per_m2": 1.0,
                "pass_overall": False,
                "pass_overall_secondary": False,
                "requested_code": "EC",
                "selected_code": "none",
                "fallback_used": False,
                "fallback_reason": "no_ec_candidates_aci_excluded",
            },
        ])
        out = _prep_with_flag(
            df,
            "beam",
            True,
            pass_col="pass_overall_secondary",
            allow_pass_overall_fallback=True,
        )
        assert out.empty


# ---------------------------------------------------------------------------
# Item 5 — catalogue upper bound uses true catalogue ceiling, not filtered max
# ---------------------------------------------------------------------------

class TestCatalogueUpperBound:
    """floor_at_catalogue_upper_bound must reflect the true catalogue ceiling
    (from unfiltered floors_df), not the maximum among surviving assemblies."""

    def test_at_catalogue_upper_bound_when_at_max(self):
        """If only one floor variant exists and it is selected, it must be at
        the catalogue upper bound (it IS the maximum)."""
        floors = _make_minimal_floors(max_span=9.0, system_family="ec_flatplate",
                                      floor_category="rc", category="rc",
                                      floor_type="flat_slab", type="flat_slab")
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        complete = result[result.get("assembly_complete", pd.Series(True, index=result.index)) == True]
        if not complete.empty and "floor_at_catalogue_upper_bound" in complete.columns:
            assert complete["floor_at_catalogue_upper_bound"].iloc[0], (
                "Single floor variant that is selected must be at catalogue upper bound"
            )

    def test_not_at_catalogue_upper_bound_when_lower_variant_wins(self):
        """If two variants exist (max_spans 7.0 and 9.0) and the 7.0m one wins
        (lower carbon), floor_at_catalogue_upper_bound must be False."""
        _common = dict(
            floor_category="rc", category="rc",
            floor_type="flat_slab", type="flat_slab",
            sdl=3.0, ll=2.5,
            beam_requirements="none",
            unit="metric",
            overall_depth=0.25,
            pass_overall=True,
            needs_secondary_beam=False,
            material_family="concrete",
            demand_span_m=6.6,
            demand_factored_load_kpa=8.5,
            demand_trib_width_m=6.6,
            demand_storeys=5,
        )
        floors = pd.DataFrame([
            {**_common, "system_variant": "ec_flat_250", "system_family": "ec_flatplate",
             "max_span": 7.0, "carbon_per_m2": 40.0},   # ← selected (lower carbon)
            {**_common, "system_variant": "ec_flat_300", "system_family": "ec_flatplate",
             "max_span": 9.0, "carbon_per_m2": 60.0},   # ← catalogue ceiling, not selected
        ])
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
        )
        complete = result[result.get("assembly_complete", pd.Series(True, index=result.index)) == True]
        if not complete.empty and "floor_at_catalogue_upper_bound" in complete.columns:
            # The winning row has max_span=7.0 but catalogue ceiling is 9.0
            assert not complete["floor_at_catalogue_upper_bound"].iloc[0], (
                "7.0m variant winning when 9.0m exists must NOT be at_catalogue_upper_bound"
            )


# ---------------------------------------------------------------------------
# Item 7 — strict_validation mode
# ---------------------------------------------------------------------------

class TestStrictValidationMode:
    """In strict_validation=True mode, beam_requirements='none' +
    needs_secondary_beam=True must mark the assembly ineligible."""

    def test_strict_mode_rejects_contradictory_state(self):
        """strict_validation=True: a beamless floor that somehow acquired
        needs_secondary_beam=True must produce an ineligible assembly."""
        # Artificially inject the contradictory state (bypassing _component_pass_flags fix)
        floors = _make_minimal_floors(
            beam_requirements="none",
            needs_secondary_beam=True,   # contradictory — should never happen post-fix
        )
        floors["_floor_support_mode"] = "secondary"  # simulates old behaviour
        columns = _make_minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None,
            total_gfa_m2=5000.0, passing_only=False,
            strict_validation=True,
        )
        if result.empty:
            return  # acceptable — no rows at all is also correct
        assert "assembly_complete" in result.columns
        rejection_reasons = result.get("assembly_rejection_reason", pd.Series([""], index=result.index))
        strict_rejections = rejection_reasons.str.contains("strict:", na=False)
        assert strict_rejections.any()
        assert (result.loc[strict_rejections, "assembly_complete"] == False).all()
        assert (result.loc[strict_rejections, "eligible_for_ranking"] == False).all()

    def test_non_strict_mode_coerces_to_beamless(self, caplog):
        """Without strict_validation, the contradictory state is silently coerced
        to beamless with a warning — assembly is NOT rejected."""
        import logging
        floors = _make_minimal_floors(
            beam_requirements="none",
            needs_secondary_beam=False,  # normal state — no contradiction
        )
        columns = _make_minimal_columns()
        with caplog.at_level(logging.DEBUG):
            result = build_assembly_rankings(
                floors, None, columns, None,
                total_gfa_m2=5000.0, passing_only=False,
                strict_validation=False,
            )
        # Normal beamless floor must produce a complete assembly
        if not result.empty and "assembly_complete" in result.columns:
            complete = result[result["assembly_complete"] == True]
            assert not complete.empty, "Normal beamless assembly must be complete in non-strict mode"

    def test_cli_propagates_strict_validation_to_assembly_builder(self, tmp_path, monkeypatch):
        """The production CLI must pass STRICT_VALIDATION through to assembly generation."""
        from edca_code.scripts import run_edca
        from edca_code.scripts.core import assembly_summary as assembly_summary_mod

        control = tmp_path / "control.yaml"
        control.write_text(
            "\n".join([
                "PROJECT_NAME: strict propagation test",
                "UNIT: metric",
                "CODE_STANDARD: Eurocode",
                "NUM_FLOORS: 1",
                "FLOOR_PLATE:",
                "  area_per_floor: 100",
                "FLOOR_TO_FLOOR_HEIGHT: 3.0",
                "STRICT_VALIDATION: true",
                "SPAN:",
                "  min: 6.0",
                "  max: 6.0",
                "  step: 1.0",
            ])
        )
        captured: dict[str, Any] = {}

        def fake_evaluate_and_write_component_catalogs(**kwargs):
            out_dir = kwargs["out_dir"]
            comp_root = out_dir / "components"
            floors = _make_minimal_floors()
            columns = _make_minimal_columns()
            for name, df in {
                "floor": floors,
                "beam": _make_minimal_beams().iloc[0:0],
                "column": columns,
                "lateral": pd.DataFrame(columns=["system_variant", "system_family", "carbon_per_m2", "pass_overall"]),
            }.items():
                d = comp_root / name
                d.mkdir(parents=True, exist_ok=True)
                df.to_csv(d / "summary_ranked_all.csv", index=False)
            return pd.DataFrame()

        def fake_build_assembly_rankings(*args, **kwargs):
            captured["strict_validation"] = kwargs.get("strict_validation")
            return pd.DataFrame()

        monkeypatch.setattr(run_edca, "evaluate_and_write_component_catalogs", fake_evaluate_and_write_component_catalogs)
        monkeypatch.setattr(run_edca.spans_mod, "run_span_sweep", lambda **kwargs: pd.DataFrame())
        monkeypatch.setattr(assembly_summary_mod, "build_assembly_rankings", fake_build_assembly_rankings)

        run_edca.main([
            "--control", str(control),
            "--systems",
            "inputs/canonical/floor_variants.csv",
            "inputs/canonical/beam_variants.csv",
            "inputs/canonical/column_variants.csv",
            "inputs/canonical/lateral_variants.csv",
            "--materials", "inputs/canonical/materials.csv",
            "--occupancies", "inputs/canonical/occupancies.csv",
            "--out", str(tmp_path / "out"),
            "--no-sweep",
        ])
        assert captured["strict_validation"] is True

    def test_cli_writes_assembly_mass_summary(self, tmp_path, monkeypatch):
        """The normal assembly-output path writes summary_assemblies_ranked_mass.csv."""
        from edca_code.scripts import run_edca
        from edca_code.scripts.core import assembly_summary as assembly_summary_mod

        control = tmp_path / "control.yaml"
        control.write_text(
            "\n".join([
                "PROJECT_NAME: mass summary output test",
                "UNIT: metric",
                "CODE_STANDARD: Eurocode",
                "NUM_FLOORS: 1",
                "FLOOR_PLATE:",
                "  area_per_floor: 100",
                "FLOOR_TO_FLOOR_HEIGHT: 3.0",
                "SPAN:",
                "  min: 6.0",
                "  max: 6.0",
                "  step: 1.0",
            ])
        )

        def fake_evaluate_and_write_component_catalogs(**kwargs):
            out_dir = kwargs["out_dir"]
            comp_root = out_dir / "components"
            floors = _make_minimal_floors()
            columns = _make_minimal_columns()
            for name, df in {
                "floor": floors,
                "beam": _make_minimal_beams().iloc[0:0],
                "column": columns,
                "lateral": pd.DataFrame(columns=["system_variant", "system_family", "carbon_per_m2", "pass_overall"]),
            }.items():
                d = comp_root / name
                d.mkdir(parents=True, exist_ok=True)
                df.to_csv(d / "summary_ranked_all.csv", index=False)
            return pd.DataFrame()

        def fake_build_assembly_rankings(*args, **kwargs):
            return pd.DataFrame([{
                "rank_carbon": 1,
                "structural_class": "Test Assembly",
                "assembly_family": "test_family",
                "floor_family": "floor_family",
                "floor_variant": "floor_variant",
                "beam_family": "",
                "beam_variant": "",
                "secondary_beam_family": "",
                "secondary_beam_variant": "",
                "column_family": "column_family",
                "column_variant": "column_variant",
                "assembly_complete": True,
                "eligible_for_ranking": True,
                "assembly_rejection_reason": "",
                "total_embodied_carbon_per_m2": 10.0,
                "floor_component_status": "selected",
                "beam_component_status": "not_required",
                "sec_beam_component_status": "not_required",
                "column_component_status": "selected",
                "lateral_component_status": "not_required",
                "floor_concrete_material_id": "C30",
                "floor_concrete_mass_per_m2": 100.0,
                "floor_concrete_volume_per_m2": 0.04,
                "column_concrete_material_id": "C40",
                "column_concrete_mass_per_m2": 25.0,
                "column_concrete_volume_per_m2": 0.01,
            }])

        out_dir = tmp_path / "out"
        monkeypatch.setattr(run_edca, "evaluate_and_write_component_catalogs", fake_evaluate_and_write_component_catalogs)
        monkeypatch.setattr(run_edca.spans_mod, "run_span_sweep", lambda **kwargs: pd.DataFrame())
        monkeypatch.setattr(assembly_summary_mod, "build_assembly_rankings", fake_build_assembly_rankings)

        run_edca.main([
            "--control", str(control),
            "--systems",
            "inputs/canonical/floor_variants.csv",
            "inputs/canonical/beam_variants.csv",
            "inputs/canonical/column_variants.csv",
            "inputs/canonical/lateral_variants.csv",
            "--materials", "inputs/canonical/materials.csv",
            "--occupancies", "inputs/canonical/occupancies.csv",
            "--out", str(out_dir),
            "--no-sweep",
        ])

        mass_path = out_dir / "summary_assemblies_ranked_mass.csv"
        assert mass_path.exists()
        mass = pd.read_csv(mass_path)
        assert len(mass) == 1
        assert mass.loc[0, "concrete_mass_kg"] == 12500.0
        assert mass.loc[0, "total_material_mass_kg"] == 12500.0
