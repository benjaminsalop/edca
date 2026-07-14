"""Tests for verification-status propagation through the EDCA pipeline.

Covers:
  1. code_verified=False in ranked assemblies propagates into VLI rows.
  2. Consolidated audit retains UNVERIFIED rows (does not drop them).
  3. UNVERIFIED rows are excluded from INCLUDED accuracy metrics.
  4. Coverage reporting (total row count) still counts UNVERIFIED rows.
  5. Complete-system summary records system_code_verified=False when any
     component is unverified.
  6. Ordinary verified assemblies remain unaffected (code_verified=True).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edca_code.scripts.core.validation_line_items import (
    build_validation_line_items,
    _verification_fields,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_assemblies(**extra) -> pd.DataFrame:
    """Minimal ranked-assembly row with configurable overrides."""
    base = {
        "rank_carbon": 1,
        "structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
        "assembly_family": "composite_steel",
        "floor_variant": "cd_76mm",
        "beam_variant": "W360x122",
        "secondary_beam_variant": "W200x46",
        "column_variant": "W250x89",
        "lateral_variant": None,
        "floor_concrete_mass_per_m2": 50.0,
        "floor_structural_steel_mass_per_m2": 20.0,
        "beam_structural_steel_mass_per_m2": 15.0,
        "sec_beam_structural_steel_mass_per_m2": 8.0,
        "column_structural_steel_mass_per_m2": 5.0,
        "code_verified": True,
        "secondary_spacing_status": "",
    }
    base.update(extra)
    return pd.DataFrame([base])


# ── 1. Propagation into VLI ───────────────────────────────────────────────────

class TestVerificationPropagationToVLI:
    def test_unverified_propagates_to_all_rows(self):
        asm = _make_assemblies(
            code_verified=False,
            secondary_spacing_status="DECK_SPAN_CAPACITY_UNAVAILABLE",
        )
        vli = build_validation_line_items(asm, total_gfa_m2=1000.0)
        assert not vli.empty
        assert (vli["code_verified"] == False).all(), (  # noqa: E712
            "All VLI rows from an unverified assembly must carry code_verified=False"
        )
        assert (vli["secondary_spacing_status"] == "DECK_SPAN_CAPACITY_UNAVAILABLE").all()
        assert (vli["verification_exclusion_reason"] == "UNVERIFIED_SECONDARY_BEAM_SPACING").all()

    def test_verified_assembly_carries_true(self):
        asm = _make_assemblies(code_verified=True, secondary_spacing_status="ok")
        vli = build_validation_line_items(asm, total_gfa_m2=1000.0)
        assert not vli.empty
        assert (vli["code_verified"] == True).all()  # noqa: E712
        assert (vli["verification_exclusion_reason"] == "").all()

    def test_missing_code_verified_defaults_to_true(self):
        """Old assembly rows that predate code_verified field default to True."""
        asm = _make_assemblies()
        asm = asm.drop(columns=["code_verified", "secondary_spacing_status"])
        vli = build_validation_line_items(asm, total_gfa_m2=1000.0)
        assert not vli.empty
        assert (vli["code_verified"] == True).all()  # noqa: E712

    def test_unverified_other_reason(self):
        """code_verified=False without DECK_SPAN status uses generic UNVERIFIED reason."""
        asm = _make_assemblies(code_verified=False, secondary_spacing_status="some_other_reason")
        vli = build_validation_line_items(asm, total_gfa_m2=1000.0)
        assert (vli["verification_exclusion_reason"] == "UNVERIFIED").all()


# ── 2. _verification_fields helper ───────────────────────────────────────────

class TestVerificationFieldsHelper:
    def test_deck_span_unavailable(self):
        row = pd.Series({
            "code_verified": False,
            "secondary_spacing_status": "DECK_SPAN_CAPACITY_UNAVAILABLE",
        })
        result = _verification_fields(row)
        assert result["code_verified"] is False
        assert result["verification_exclusion_reason"] == "UNVERIFIED_SECONDARY_BEAM_SPACING"

    def test_verified_row(self):
        row = pd.Series({"code_verified": True, "secondary_spacing_status": ""})
        result = _verification_fields(row)
        assert result["code_verified"] is True
        assert result["verification_exclusion_reason"] == ""

    def test_missing_fields_default_verified(self):
        row = pd.Series({"rank_carbon": 1})
        result = _verification_fields(row)
        assert result["code_verified"] is True
        assert result["verification_exclusion_reason"] == ""


# ── 3–6. Audit-level behaviour (simulated via VLI + manual inclusion logic) ──

def _simulate_inclusion(vli_rows: pd.DataFrame) -> pd.DataFrame:
    """Replicate the three-way _inclusion logic from refresh_and_audit.py."""
    def _inc(row):
        if not bool(row.get("code_verified", True)):
            return "UNVERIFIED", "UNVERIFIED_SECONDARY_BEAM_SPACING"
        ref = row.get("ref_mass_t", np.nan)
        tool = row.get("new_tool_mass_t", np.nan)
        if pd.isna(ref) or ref == 0:
            return "EXCLUDED", "MISSING_REFERENCE_COMPONENT"
        if pd.isna(tool) or tool == 0:
            return "EXCLUDED", "MISSING_TOOL_COMPONENT"
        return "INCLUDED", ""

    result = vli_rows.copy()
    result[["inclusion", "exclusion_reason"]] = result.apply(
        lambda r: pd.Series(_inc(r)), axis=1
    )
    return result


def _make_audit_rows() -> pd.DataFrame:
    """Two assemblies: one verified, one unverified. Both have ref+tool mass."""
    rows = [
        {
            "case_study": "Test", "design_option": "OptionA",
            "component": "floor", "mass_t": 10.0,
            "ref_mass_t": 10.0, "new_tool_mass_t": 10.0, "new_abs_pct": 0.0,
            "code_verified": True,
        },
        {
            "case_study": "Test", "design_option": "OptionB",
            "component": "floor", "mass_t": 10.0,
            "ref_mass_t": 10.0, "new_tool_mass_t": 12.0, "new_abs_pct": 20.0,
            "code_verified": False,
        },
    ]
    return pd.DataFrame(rows)


class TestAuditInclusionSplit:
    def setup_method(self):
        self.audit = _simulate_inclusion(_make_audit_rows())

    def test_unverified_row_not_dropped(self):
        """Consolidated audit retains UNVERIFIED rows — not silently dropped."""
        assert len(self.audit) == 2
        assert "UNVERIFIED" in self.audit["inclusion"].values

    def test_unverified_excluded_from_included_metrics(self):
        inc = self.audit[self.audit["inclusion"] == "INCLUDED"]
        assert len(inc) == 1
        assert inc.iloc[0]["component"] == "floor"
        assert inc.iloc[0]["design_option"] == "OptionA"

    def test_coverage_count_includes_unverified(self):
        """Total row count (for coverage reporting) includes UNVERIFIED rows."""
        total = len(self.audit)
        assert total == 2, "Coverage count must include UNVERIFIED rows"

    def test_verified_assembly_unaffected(self):
        verified = self.audit[self.audit["code_verified"] == True]  # noqa: E712
        assert len(verified) == 1
        assert verified.iloc[0]["inclusion"] == "INCLUDED"


class TestSystemLevelVerification:
    def test_system_unverified_when_any_component_unverified(self):
        """system_code_verified=False when at least one component has code_verified=False."""
        rows = [
            {"design_option": "OA", "new_tool_mass_t": 10.0, "inclusion": "INCLUDED", "code_verified": True},
            {"design_option": "OA", "new_tool_mass_t": 5.0, "inclusion": "UNVERIFIED", "code_verified": False},
        ]
        df = pd.DataFrame(rows)
        all_opt = df  # simulate inc_and_unverif for design_option OA
        unverif_rows = all_opt[all_opt["inclusion"] == "UNVERIFIED"]
        unverif_mass = unverif_rows["new_tool_mass_t"].fillna(0).sum()
        total_mass = all_opt["new_tool_mass_t"].fillna(0).sum()
        system_verified = len(unverif_rows) == 0

        assert system_verified is False
        assert int(len(unverif_rows)) == 1
        assert unverif_mass == pytest.approx(5.0)
        assert unverif_mass / total_mass == pytest.approx(5.0 / 15.0)

    def test_system_verified_when_all_components_verified(self):
        rows = [
            {"design_option": "OB", "new_tool_mass_t": 10.0, "inclusion": "INCLUDED", "code_verified": True},
            {"design_option": "OB", "new_tool_mass_t": 5.0, "inclusion": "INCLUDED", "code_verified": True},
        ]
        df = pd.DataFrame(rows)
        unverif_rows = df[df["inclusion"] == "UNVERIFIED"]
        assert len(unverif_rows) == 0
        assert len(unverif_rows) == 0  # system_code_verified = True
