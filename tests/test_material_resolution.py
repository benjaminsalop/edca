"""Regression tests for material-ID alias resolution.

Covers:
  F1 — CONC_30MPA must resolve to concrete_30mpa (f_ck = 30 MPa), not concrete (C40).
  F5 — CONC_40MPA must resolve to concrete_40mpa; concrete_30mpa and concrete_40mpa
       must differ in grade and must not cross-resolve.
  Invariance — canonical IDs pass through unchanged; unrecognised IDs pass through unchanged.
"""
import math
import pathlib
import unittest

import pandas as pd

# ---------------------------------------------------------------------------
# Import the function under test
# ---------------------------------------------------------------------------
from edca_code.scripts.setup.loaders import normalize_material_ref

# Path to materials catalogue
_MATERIALS_CSV = (
    pathlib.Path(__file__).parent.parent
    / "inputs" / "source" / "presets" / "materials" / "materials.csv"
)


def _load_materials() -> pd.DataFrame:
    return pd.read_csv(_MATERIALS_CSV)


class TestNormalizeMaterialRef(unittest.TestCase):
    # ── F1: CONC_30MPA → concrete_30mpa ────────────────────────────────────

    def test_conc_30mpa_resolves_to_concrete_30mpa(self):
        self.assertEqual(normalize_material_ref("CONC_30MPA"), "concrete_30mpa")

    def test_conc_30mpa_lower_also_resolves(self):
        # normalize_material_ref uppercases before alias lookup, so any casing works
        self.assertEqual(normalize_material_ref("conc_30mpa"), "concrete_30mpa")

    def test_conc_30mpa_does_not_resolve_to_concrete(self):
        result = normalize_material_ref("CONC_30MPA")
        self.assertNotEqual(result, "concrete",
                            "CONC_30MPA must not alias to 'concrete' (C40)")

    # ── F5: CONC_40MPA → concrete_40mpa ────────────────────────────────────

    def test_conc_40mpa_resolves_to_concrete_40mpa(self):
        self.assertEqual(normalize_material_ref("CONC_40MPA"), "concrete_40mpa")

    def test_conc_40mpa_does_not_resolve_to_concrete(self):
        result = normalize_material_ref("CONC_40MPA")
        self.assertNotEqual(result, "concrete",
                            "CONC_40MPA should resolve to concrete_40mpa, not the deprecated alias")

    # ── Grade isolation: C30 and C40 must not cross-resolve ────────────────

    def test_c30_and_c40_resolve_to_different_ids(self):
        r30 = normalize_material_ref("CONC_30MPA")
        r40 = normalize_material_ref("CONC_40MPA")
        self.assertNotEqual(r30, r40,
                            "C30 and C40 must resolve to distinct material IDs")

    # ── Other legacy IDs ───────────────────────────────────────────────────

    def test_conc_4000psi(self):
        self.assertEqual(normalize_material_ref("CONC_4000PSI"), "concrete_4000psi")

    def test_conc_5000psi(self):
        self.assertEqual(normalize_material_ref("CONC_5000PSI"), "concrete_5000psi")

    def test_screed_generic(self):
        self.assertEqual(normalize_material_ref("SCREED_GENERIC"), "screed")

    # ── Canonical IDs pass through unchanged ──────────────────────────────

    def test_canonical_concrete_30mpa_passes_through(self):
        self.assertEqual(normalize_material_ref("concrete_30mpa"), "concrete_30mpa")

    def test_canonical_concrete_40mpa_passes_through(self):
        self.assertEqual(normalize_material_ref("concrete_40mpa"), "concrete_40mpa")

    def test_canonical_concrete_deprecated_alias_passes_through(self):
        # "concrete" is the deprecated C40 alias; it still resolves to itself
        self.assertEqual(normalize_material_ref("concrete"), "concrete")

    # ── None / null handling ──────────────────────────────────────────────

    def test_none_returns_none(self):
        self.assertIsNone(normalize_material_ref(None))

    def test_unrecognised_passes_through(self):
        self.assertEqual(normalize_material_ref("some_exotic_id"), "some_exotic_id")


class TestMaterialsCatalogueGrades(unittest.TestCase):
    """Verify the materials CSV contains the expected grade records."""

    def setUp(self):
        self.mat = _load_materials()
        self.mat.set_index("material_id", inplace=True)

    def test_concrete_30mpa_exists(self):
        self.assertIn("concrete_30mpa", self.mat.index)

    def test_concrete_40mpa_exists(self):
        self.assertIn("concrete_40mpa", self.mat.index)

    def test_concrete_30mpa_fck(self):
        fck = float(self.mat.loc["concrete_30mpa", "concrete_f_ck"])
        self.assertAlmostEqual(fck, 30.0, places=1,
                               msg="concrete_30mpa must have f_ck = 30 MPa")

    def test_concrete_40mpa_fck(self):
        fck = float(self.mat.loc["concrete_40mpa", "concrete_f_ck"])
        self.assertAlmostEqual(fck, 40.0, places=1,
                               msg="concrete_40mpa must have f_ck = 40 MPa")

    def test_c30_and_c40_have_different_fck(self):
        fck30 = float(self.mat.loc["concrete_30mpa", "concrete_f_ck"])
        fck40 = float(self.mat.loc["concrete_40mpa", "concrete_f_ck"])
        self.assertNotAlmostEqual(fck30, fck40, places=1,
                                  msg="C30 and C40 must have distinct f_ck values")

    def test_deprecated_concrete_alias_fck_is_40(self):
        fck = float(self.mat.loc["concrete", "concrete_f_ck"])
        self.assertAlmostEqual(fck, 40.0, places=1,
                               msg="'concrete' deprecated alias must still record f_ck = 40 MPa")


if __name__ == "__main__":
    unittest.main()
