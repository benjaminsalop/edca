"""Integration tests for material resolution through the full production loader.

Item 4: CONC_30MPA and CONC_40MPA must resolve to the correct canonical IDs
  and correct f_ck values via the production normalize_material_ref path.
  Neither may silently fall back to the generic 'concrete' (C40) row.

Item 6 (grade-specific exclusions): Tests for which component labels trigger
  MATERIAL_GRADE_NOT_REPRESENTED vs which do not.

Item 7 (F2 contradiction validation): validate_unit_code_consistency() warns
  only when CODE_FAMILY and CODE_STANDARD unambiguously imply different design
  families (e.g. CODE_FAMILY=EC + CODE_STANDARD=ASCE 7).  UNIT is independent
  of CODE_FAMILY — UNIT=metric + CODE_FAMILY=ASCE is a valid combination and
  must NOT produce a warning.
"""

import pathlib
import re
import unittest

import pandas as pd

from edca_code.scripts.setup.loaders import normalize_material_ref

_MATERIALS_CSV = (
    pathlib.Path(__file__).parent.parent
    / "inputs" / "source" / "presets" / "materials" / "materials.csv"
)

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_materials() -> pd.DataFrame:
    df = pd.read_csv(_MATERIALS_CSV)
    df.set_index("material_id", inplace=True)
    return df

def _resolve_and_lookup(legacy_id: str, mat_df: pd.DataFrame) -> dict:
    """Resolve a legacy ID through normalize_material_ref then look up in catalogue."""
    canonical = normalize_material_ref(legacy_id)
    if canonical is None or canonical not in mat_df.index:
        return {"canonical": canonical, "found": False, "fck": None}
    row = mat_df.loc[canonical]
    fck_raw = row.get("concrete_f_ck", None)
    try:
        fck = float(fck_raw)
    except (TypeError, ValueError):
        fck = None
    return {"canonical": canonical, "found": True, "fck": fck}


# ──────────────────────────────────────────────────────────────────────────────
# Item 4: full production material loader integration
# ──────────────────────────────────────────────────────────────────────────────

class TestFullLoaderIntegration(unittest.TestCase):
    """Each legacy ID resolves to the correct canonical row through the loader."""

    def setUp(self):
        self.mat = _load_materials()

    # CONC_30MPA path ----------------------------------------------------------

    def test_conc_30mpa_resolves_and_has_fck_30(self):
        r = _resolve_and_lookup("CONC_30MPA", self.mat)
        self.assertTrue(r["found"], f"canonical ID '{r['canonical']}' not found in materials catalogue")
        self.assertEqual(r["canonical"], "concrete_30mpa")
        self.assertAlmostEqual(r["fck"], 30.0, places=1)

    def test_conc_30mpa_does_not_fall_back_to_generic_concrete(self):
        canonical = normalize_material_ref("CONC_30MPA")
        self.assertNotEqual(canonical, "concrete",
                            "CONC_30MPA must not resolve to deprecated 'concrete' (C40)")

    # CONC_40MPA path ----------------------------------------------------------

    def test_conc_40mpa_resolves_and_has_fck_40(self):
        r = _resolve_and_lookup("CONC_40MPA", self.mat)
        self.assertTrue(r["found"], f"canonical ID '{r['canonical']}' not found in materials catalogue")
        self.assertEqual(r["canonical"], "concrete_40mpa")
        self.assertAlmostEqual(r["fck"], 40.0, places=1)

    def test_conc_40mpa_does_not_fall_back_to_generic_concrete(self):
        canonical = normalize_material_ref("CONC_40MPA")
        self.assertNotEqual(canonical, "concrete",
                            "CONC_40MPA must not resolve to deprecated 'concrete' (C40)")

    # Grade isolation ----------------------------------------------------------

    def test_c30_and_c40_produce_different_fck(self):
        r30 = _resolve_and_lookup("CONC_30MPA", self.mat)
        r40 = _resolve_and_lookup("CONC_40MPA", self.mat)
        self.assertNotAlmostEqual(r30["fck"], r40["fck"], places=1,
                                  msg="C30 and C40 paths must produce distinct f_ck values")

    # Stale parquet / user-supplied legacy IDs follow the same path ------------

    def test_legacy_conc_5000psi_resolves_to_catalogue(self):
        r = _resolve_and_lookup("CONC_5000PSI", self.mat)
        self.assertTrue(r["found"])
        self.assertEqual(r["canonical"], "concrete_5000psi")

    def test_legacy_screed_generic_resolves_to_catalogue(self):
        r = _resolve_and_lookup("SCREED_GENERIC", self.mat)
        self.assertTrue(r["found"])
        self.assertEqual(r["canonical"], "screed")

    def test_canonical_ids_pass_through_and_resolve(self):
        for mat_id in ("concrete_30mpa", "concrete_40mpa", "concrete"):
            with self.subTest(mat_id=mat_id):
                r = _resolve_and_lookup(mat_id, self.mat)
                self.assertTrue(r["found"], f"canonical ID '{mat_id}' missing from catalogue")
                self.assertEqual(r["canonical"], mat_id)

    def test_generic_concrete_deprecated_alias_still_resolves(self):
        # 'concrete' is retained as deprecated alias with fck=40
        r = _resolve_and_lookup("concrete", self.mat)
        self.assertTrue(r["found"])
        self.assertAlmostEqual(r["fck"], 40.0, places=1)


# ──────────────────────────────────────────────────────────────────────────────
# Item 6: grade-specific exclusion logic
# ──────────────────────────────────────────────────────────────────────────────

# Replicate the exclusion regex from refresh_and_audit.py for testing
_EC_GRADE_RE = re.compile(r'\bC\d{2}/\d{2}\b', re.IGNORECASE)

def _is_grade_not_represented(label: str) -> bool:
    """Return True only when the label carries an EC fck/fck_cube notation."""
    return bool(_EC_GRADE_RE.search(label)) and "concrete" in label.lower()


class TestGradeSpecificExclusion(unittest.TestCase):
    """MATERIAL_GRADE_NOT_REPRESENTED fires on EC notation only, not on other labels."""

    # Should trigger ─────────────────────────────────────────────────────────

    def test_c20_25_concrete_slabs_excluded(self):
        self.assertTrue(_is_grade_not_represented("C20/25 Concrete Slabs"))

    def test_c32_40_columns_excluded(self):
        self.assertTrue(_is_grade_not_represented("C32/40 Concrete Columns"))

    def test_mixed_case_grade_excluded(self):
        self.assertTrue(_is_grade_not_represented("c32/40 concrete columns"))

    # Should NOT trigger ──────────────────────────────────────────────────────

    def test_4000_psi_not_excluded(self):
        # Imperial strength label — no EC notation; must not be excluded
        self.assertFalse(_is_grade_not_represented("4000 psi Concrete Slab"))

    def test_30_mpa_not_excluded(self):
        # Metric strength label without EC slash notation
        self.assertFalse(_is_grade_not_represented("30 MPa Concrete"))

    def test_bare_concrete_not_excluded(self):
        self.assertFalse(_is_grade_not_represented("Concrete Slabs"))

    def test_concrete_40mpa_canonical_id_not_excluded(self):
        # A tool component label that happens to mention the canonical material ID
        self.assertFalse(_is_grade_not_represented("floor:concrete_40mpa"))

    def test_c20_without_slash_not_excluded(self):
        # "C20" alone — not the EC fck/fck_cube pattern
        self.assertFalse(_is_grade_not_represented("C20 concrete"))

    def test_rebar_grade_not_excluded(self):
        # rebar grade label containing concrete context
        self.assertFalse(_is_grade_not_represented("B500-B rebar in concrete"))

    def test_non_concrete_c20_25_not_excluded(self):
        # EC notation present but the component is not concrete
        self.assertFalse(_is_grade_not_represented("C20/25 steel bolts"))


# ──────────────────────────────────────────────────────────────────────────────
# Item 7: unit / code-standard contradiction validation
# ──────────────────────────────────────────────────────────────────────────────

class TestUnitCodeContradiction(unittest.TestCase):
    """validate_unit_code_consistency() warns only on intra-standard contradictions.

    UNIT is independent of CODE_FAMILY.  UNIT=metric + CODE_FAMILY=ASCE is a
    valid combination (metric project geometry, US design codes) and must not warn.
    Warnings are only emitted when CODE_FAMILY and CODE_STANDARD unambiguously
    imply different families.
    """

    def _cf(self, unit, code_standard=None, code_family=None):
        from edca_code.scripts.core.parse import ControlFile
        raw = {
            "UNIT": unit,
            "NUM_FLOORS": 6,
            "FLOOR_TO_FLOOR_HEIGHT": 3.5,
            "FLOOR_PLATE": {"mode": "area", "area_per_floor": 1000},
            "SPANS": {"mode": "list", "range": [9.0]},
        }
        if code_standard is not None:
            raw["CODE_STANDARD"] = code_standard
        if code_family is not None:
            raw["CODE_FAMILY"] = code_family
        return ControlFile(raw)

    # UNIT-based combinations — all valid, must NOT warn ─────────────────────

    def test_metric_geometry_asce_no_warning(self):
        # UNIT=metric + CODE_FAMILY=ASCE is valid: metric m² inputs, ASCE design
        cf = self._cf("metric", code_family="ASCE")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0,
                         "UNIT=metric + CODE_FAMILY=ASCE is a valid combination and must not warn")

    def test_metric_geometry_asce_via_code_standard_no_warning(self):
        # CODE_STANDARD=ASCE with no CODE_FAMILY — no contradiction, no warning
        cf = self._cf("metric", code_standard="ASCE")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0,
                         "CODE_STANDARD=ASCE with no explicit CODE_FAMILY is not a contradiction")

    def test_metric_geometry_eurocode_no_warning(self):
        cf = self._cf("metric", code_family="EC")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0)

    def test_imperial_geometry_no_code_no_warning(self):
        cf = self._cf("imperial")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0)

    def test_imperial_geometry_eurocode_no_warning(self):
        # UNIT=imperial + CODE_FAMILY=EC is unusual but not a code contradiction
        cf = self._cf("imperial", code_family="EC")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0)

    def test_metric_geometry_no_code_no_warning(self):
        cf = self._cf("metric")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0)

    def test_kumar_pattern_metric_asce_no_warning(self):
        # Kumar control file: metric geometry + ASCE design basis — valid, no warning
        cf = self._cf("metric", code_family="ASCE")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0,
                         "Kumar-pattern (metric geometry + ASCE) must NOT produce a warning")

    # Intra-standard contradictions — must warn ───────────────────────────────

    def test_asce_family_with_eurocode_standard_warns(self):
        # CODE_FAMILY=ASCE but CODE_STANDARD=EN1990 is a genuine contradiction
        cf = self._cf("metric", code_family="ASCE", code_standard="EN1990")
        warns = cf.validate_unit_code_consistency()
        self.assertGreater(len(warns), 0,
                           "CODE_FAMILY=ASCE + CODE_STANDARD=EN1990 must warn")
        self.assertTrue(any("ASCE" in w and "EC" in w for w in warns),
                        f"Warning should name both families; got: {warns}")

    def test_ec_family_with_asce_standard_warns(self):
        # CODE_FAMILY=EC but CODE_STANDARD=ASCE 7 is a genuine contradiction
        cf = self._cf("metric", code_family="EC", code_standard="ASCE 7")
        warns = cf.validate_unit_code_consistency()
        self.assertGreater(len(warns), 0,
                           "CODE_FAMILY=EC + CODE_STANDARD=ASCE 7 must warn")

    def test_ec_family_with_aci_standard_warns(self):
        # CODE_FAMILY=EC but CODE_STANDARD=ACI 318 is a genuine contradiction
        cf = self._cf("metric", code_family="EC", code_standard="ACI318")
        warns = cf.validate_unit_code_consistency()
        self.assertGreater(len(warns), 0,
                           "CODE_FAMILY=EC + CODE_STANDARD=ACI318 must warn")

    def test_ambiguous_code_standard_no_warning(self):
        # CODE_STANDARD value doesn't clearly map to a family — no warning
        cf = self._cf("metric", code_family="ASCE", code_standard="national annex")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0,
                         "Ambiguous CODE_STANDARD should not produce a false contradiction warning")


class TestValidateUnitCodeConsistencyRuntime(unittest.TestCase):
    """Integration: validate_unit_code_consistency() behaves correctly when called
    at pipeline startup (as wired in run_edca.py after ControlFile.from_path).

    These tests simulate the runtime call path — constructing a ControlFile the
    same way run_edca does and verifying the warning output.
    """

    def _cf(self, unit, code_family=None, code_standard=None):
        from edca_code.scripts.core.parse import ControlFile
        raw = {
            "UNIT": unit,
            "NUM_FLOORS": 5,
            "FLOOR_PLATE": {"mode": "area", "area_per_floor": 800},
            "FLOOR_TO_FLOOR_HEIGHT": 3.5,
            "SPANS": {"mode": "list", "range": [6.0]},
        }
        if code_family is not None:
            raw["CODE_FAMILY"] = code_family
        if code_standard is not None:
            raw["CODE_STANDARD"] = code_standard
        return ControlFile(raw)

    def test_contradictory_explicit_declarations_warn_at_startup(self):
        """Contradictory explicit declarations must produce a warning on startup."""
        cf = self._cf("metric", code_family="ASCE", code_standard="EN1990")
        warns = cf.validate_unit_code_consistency()
        self.assertGreater(len(warns), 0,
                           "CODE_FAMILY=ASCE + CODE_STANDARD=EN1990 must warn at pipeline startup")

    def test_metric_asce_does_not_warn_at_startup(self):
        """UNIT=metric + CODE_FAMILY=ASCE is a valid combination; must not warn."""
        cf = self._cf("metric", code_family="ASCE", code_standard="ASCE 7-22")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0,
                         "metric + ASCE must never warn — metric geometry with ASCE design codes is valid")

    def test_imperial_ec_does_not_warn_at_startup(self):
        """UNIT=imperial + CODE_FAMILY=EC must not warn (unit system is independent of design code)."""
        cf = self._cf("imperial", code_family="EC", code_standard="EN1990")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0,
                         "imperial + EC must not warn — unit system mismatch is not a code contradiction")

    def test_no_code_family_no_warn(self):
        """No CODE_FAMILY declared — nothing to contradict; no warning."""
        cf = self._cf("metric", code_standard="ASCE 7-22")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0)

    def test_no_code_standard_no_warn(self):
        """No CODE_STANDARD declared — nothing to contradict; no warning."""
        cf = self._cf("metric", code_family="ASCE")
        warns = cf.validate_unit_code_consistency()
        self.assertEqual(len(warns), 0)


if __name__ == "__main__":
    unittest.main()
