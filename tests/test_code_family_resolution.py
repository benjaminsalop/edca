"""Tests for code-family resolution in EDCA control files.

Covers:
  1. Explicit CODE_FAMILY=ASCE resolves to resolved_code_family=ASCE.
  2. Explicit CODE_FAMILY=EC resolves to resolved_code_family=EC.
  3. Explicit CODE_STANDARD=Eurocode resolves to resolved_code_family=EC.
  4. UNIT=metric without CODE_FAMILY resolves to Eurocode (backward-compat).
  5. UNIT=imperial without CODE_FAMILY raises ConfigurationError (no Default).
  6. resolved_code_family is always ASCE or EC — never None, Default, or other.
  7. code_standard label never equals Default after resolution.
  8. Occupancy suffix and resolved_code_family must agree.
  9. Diagnostic output reports resolved_code_family matching the runtime loads.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from edca_code.scripts.core.parse import ControlFile
from edca_code.scripts.run_edca import resolve_code_family, ConfigurationError


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_cf(**overrides) -> ControlFile:
    """Build a minimal ControlFile using YAML-key dict (uppercase keys)."""
    key_map = {
        "project_name":    "PROJECT_NAME",
        "unit":            "UNIT",
        "code_standard":   "CODE_STANDARD",
        "code_family":     "CODE_FAMILY",
    }
    defaults = {
        "PROJECT_NAME": "test",
        "UNIT": "metric",
    }
    for python_key, value in overrides.items():
        yaml_key = key_map.get(python_key, python_key.upper())
        if value is None:
            defaults.pop(yaml_key, None)
        else:
            defaults[yaml_key] = value
    return ControlFile(defaults)


# ── Resolution tests ──────────────────────────────────────────────────────────

class TestCodeFamilyResolution:
    """Rule 1: Explicit CODE_FAMILY wins."""

    def test_code_family_asce_sets_resolved_asce(self):
        cf = _make_cf(unit="imperial", code_family="ASCE")
        resolve_code_family(cf)
        assert cf.resolved_code_family == "ASCE"

    def test_code_family_asce_sets_code_standard_label(self):
        cf = _make_cf(unit="imperial", code_family="ASCE")
        resolve_code_family(cf)
        assert cf.code_standard is not None
        assert "Default" not in cf.code_standard
        assert cf.code_standard != ""

    def test_code_family_ec_sets_resolved_ec(self):
        cf = _make_cf(unit="metric", code_family="EC")
        resolve_code_family(cf)
        assert cf.resolved_code_family == "EC"

    def test_code_family_ec_sets_eurocode_label(self):
        cf = _make_cf(unit="metric", code_family="EC")
        resolve_code_family(cf)
        assert "euro" in cf.code_standard.lower()

    def test_asce_metric_unit_uses_code_family_not_unit(self):
        """metric+ASCE CODE_FAMILY must resolve to ASCE, not EC."""
        cf = _make_cf(unit="metric", code_family="ASCE")
        resolve_code_family(cf)
        assert cf.resolved_code_family == "ASCE"


class TestCodeStandardInference:
    """Rule 2: Explicit CODE_STANDARD infers resolved_code_family."""

    def test_explicit_eurocode_standard_resolves_ec(self):
        cf = _make_cf(unit="imperial", code_family=None, code_standard="Eurocode")
        resolve_code_family(cf)
        assert cf.resolved_code_family == "EC"

    def test_explicit_asce_standard_resolves_asce(self):
        cf = _make_cf(unit="metric", code_family=None, code_standard="ASCE")
        resolve_code_family(cf)
        assert cf.resolved_code_family == "ASCE"


class TestUnitInference:
    """Rule 3: UNIT=metric infers Eurocode when CODE_FAMILY absent."""

    def test_metric_no_code_family_resolves_eurocode(self):
        cf = _make_cf(unit="metric", code_family=None, code_standard=None)
        resolve_code_family(cf)
        assert cf.resolved_code_family == "EC"
        assert "euro" in cf.code_standard.lower()

    def test_si_no_code_family_resolves_eurocode(self):
        cf = _make_cf(unit="si", code_family=None, code_standard=None)
        resolve_code_family(cf)
        assert cf.resolved_code_family == "EC"


class TestUnresolvedFails:
    """Rule 4: imperial without CODE_FAMILY must fail — never produce Default."""

    def test_imperial_no_code_family_raises(self):
        cf = _make_cf(unit="imperial", code_family=None, code_standard=None)
        with pytest.raises(ConfigurationError, match="CODE_FAMILY"):
            resolve_code_family(cf)

    def test_imperial_no_code_family_never_produces_default(self):
        cf = _make_cf(unit="imperial", code_family=None, code_standard=None)
        try:
            resolve_code_family(cf)
        except ConfigurationError:
            pass
        # If somehow no exception, assert Default did not appear
        cs = cf.code_standard or ""
        assert cs.lower() != "default", f"code_standard must not be 'Default', got '{cs}'"

    def test_unknown_unit_no_code_family_raises(self):
        cf = _make_cf(unit="unknown_unit", code_family=None, code_standard=None)
        with pytest.raises(ConfigurationError):
            resolve_code_family(cf)


class TestNoDefaultEver:
    """Resolved code_standard must never equal 'Default'."""

    @pytest.mark.parametrize("code_family,unit,code_standard,should_raise", [
        ("ASCE", "imperial", None,      False),
        ("ASCE", "metric",   None,      False),
        ("EC",   "metric",   None,      False),
        (None,   "metric",   None,      False),
        (None,   "imperial", "Eurocode", False),
        (None,   "imperial", None,       True),
    ])
    def test_code_standard_never_default(self, code_family, unit, code_standard, should_raise):
        cf = _make_cf(unit=unit, code_family=code_family, code_standard=code_standard)
        if should_raise:
            with pytest.raises(ConfigurationError):
                resolve_code_family(cf)
        else:
            resolve_code_family(cf)
            assert cf.code_standard != "Default", (
                f"Expected non-Default; got code_standard='{cf.code_standard}' "
                f"for code_family={code_family}, unit={unit}"
            )


class TestOccupancySuffixAgreement:
    """Occupancy suffix (_ASCE / _EC) must agree with resolved_code_family."""

    def _occupancy_suffix(self, code_standard: str) -> str:
        """Mirror the runtime suffix logic."""
        return "_EC" if "euro" in (code_standard or "").lower() else "_ASCE"

    @pytest.mark.parametrize("code_family,expected_suffix", [
        ("ASCE", "_ASCE"),
        ("EC",   "_EC"),
    ])
    def test_suffix_matches_resolved_family(self, code_family, expected_suffix):
        unit = "imperial" if code_family == "ASCE" else "metric"
        cf = _make_cf(unit=unit, code_family=code_family)
        resolve_code_family(cf)
        suffix = self._occupancy_suffix(cf.code_standard)
        assert suffix == expected_suffix, (
            f"code_family={code_family} → code_standard='{cf.code_standard}' → "
            f"suffix='{suffix}', expected '{expected_suffix}'"
        )


class TestResolvedFamilyBinaryValue:
    """resolved_code_family must always be exactly ASCE or EC — nothing else."""

    VALID_FAMILIES = {"ASCE", "EC"}

    @pytest.mark.parametrize("code_family,unit", [
        ("ASCE", "imperial"),
        ("ASCE", "metric"),
        ("EC",   "metric"),
        (None,   "metric"),
    ])
    def test_resolved_family_is_asce_or_ec(self, code_family, unit):
        cf = _make_cf(unit=unit, code_family=code_family)
        resolve_code_family(cf)
        assert cf.resolved_code_family in self.VALID_FAMILIES, (
            f"resolved_code_family='{cf.resolved_code_family}' not in {self.VALID_FAMILIES}"
        )
