"""Documents the current, honest status of Zeitz PT output -- still zero, but
for a precisely-diagnosed, different reason than previously believed.

This is an xfail, not a skip or a silently-passing assertion: it records that
the acceptance criterion "Zeitz PT produces a nonzero floor-system result" is
NOT met, for a specific, evidenced reason, so a future session (or CI) gets an
explicit, visible signal the moment this is fixed (the xfail will start
failing, i.e. XPASS) rather than the test being silently absent.

History, so the mechanism isn't re-investigated from scratch:
  1. control_file_zeitz_pt.yaml geometry was fixed (double-halved span, stale
     timber-template comments) -- see git history.
  2. The derived PT-primary-beam floor family's half-span eligibility was
     fixed -- see test_pt_primary_beam_derived_span_eligibility.py.
  3. 2026-07-21 (AISC-fix pass): the AISC beam catalog max_span/depth-ratio
     eligibility defect (test_aisc_max_span_catalog_defect.py) was diagnosed
     and then GENUINELY FIXED in production
     (_steel_beam_code_check_rows in run_edca.py). Directly re-running this
     control confirms the fix works at the component level: steel beam
     eligibility for the ~17.9m demand went from 0/289 to 82/289 AISC rows
     passing (outputs/resync_20260721/targeted_aisc_fix/zeitz_pt/). This was
     PREVIOUSLY (incorrectly) believed to be the reason Zeitz PT was zero.

CORRECTED finding (this pass, after actually implementing and running the
fix, not merely diagnosing it): the AISC beam fix does NOT explain Zeitz PT's
zero output. Reconstructing assembly_summary.build_assembly_rankings()
directly from the fixed component-level candidates DOES produce a complete,
eligible "CIP PT Flat Slab Floor, Steel Primary Beams, Steel Secondary Beams,
Steel Columns" assembly -- proving the beam fix is sufficient at that layer.
But the real blocker is a SEPARATE, distinct mechanism: the only PT slab
depth in the whole catalog that genuinely passes moment/shear/deflection/span
at this demand is `ec_pt_flatplate_300` (beam-supported "_primary_beams"
derivation, 300mm), and that row is tagged `unit=metric`. This control file
specifies `UNIT: imperial` / `CODE_FAMILY: ASCE` (matching the real building's
US-code origin), and run_edca.py's `_load_comp()` helper filters component
rows to the manifest's own unit family before assembly ranking -- correctly,
by its own logic, excluding this metric-tagged row. The only imperial/ACI-
native PT depths in the catalog (`pt_flat_10in_aci`, `pt_flat_12in_aci`) never
pass span/moment/deflection at this demand (0/12 rows each, both before and
after the AISC fix -- this defect is not beam-related at all).

This is a genuinely different, not-yet-fixed defect (a catalog depth-series
population gap in the imperial/ACI PT family, or possibly an overly strict
unit/code-family segregation rule) -- out of scope for the AISC beam
eligibility repair. Not reclassified as `fixed_control_defect`; corrected to
`unsupported_structural_system` in validation_root_causes.csv (no PT floor
system exists in the code-family-consistent catalog subset that is genuinely
adequate at this span).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ZEITZ_PT_SUMMARY = REPO_ROOT / "outputs/resync_20260721/targeted_aisc_fix/zeitz_pt/summary_assemblies_ranked_mass.csv"


@pytest.mark.xfail(
    reason=(
        "AISC beam eligibility is now genuinely fixed and verified for this manifest (82/289 "
        "AISC rows now pass at the ~17.9m demand, up from 0/289) -- but this was never the "
        "actual blocker for Zeitz PT specifically. The real, precisely-diagnosed cause is a "
        "separate unit/code-family catalog gap: the only genuinely-adequate PT slab depth "
        "(ec_pt_flatplate_300, beam-supported derivation) is tagged unit=metric, and this "
        "manifest's UNIT=imperial/CODE_FAMILY=ASCE control file causes run_edca.py's "
        "_load_comp() to correctly exclude it before assembly ranking; the only imperial/ACI "
        "PT depths in the catalog never pass span/moment/deflection at this demand. Will "
        "XPASS once an imperial-native PT depth series adequate at this span is added to the "
        "catalog, or the unit-segregation rule is reconsidered for catalog families with no "
        "code-appropriate equivalent -- neither attempted here (out of scope for the AISC "
        "beam eligibility repair)."
    ),
    strict=True,
)
def test_zeitz_pt_produces_nonzero_floor_mass():
    if not ZEITZ_PT_SUMMARY.exists():
        pytest.skip(f"{ZEITZ_PT_SUMMARY} not found -- targeted post-fix run not available")
    df = pd.read_csv(ZEITZ_PT_SUMMARY, low_memory=False)
    # Precast Double Tee / Hollowcore systems also carry a nonzero floor_pt_mass_kg
    # (prestressed strand in precast concrete -- a real but DIFFERENT PT application
    # from the reference's own cast-in-place PT flat slab). Checking floor_pt_mass_kg
    # across ALL structural classes would false-positive on those; this must be
    # specifically the CIP PT Flat Slab structural class the Zeitz PT reference
    # option actually represents.
    pt_rows = df[df["structural_class"].astype(str).str.contains("PT Flat Slab", na=False)]
    assert not pt_rows.empty, "expected a 'CIP PT Flat Slab Floor' structural_class row in the assembly output"
    pt_mass = pt_rows.get("floor_pt_mass_kg", pd.Series([0.0]))
    assert pt_mass.fillna(0).gt(0).any(), "expected the CIP PT Flat Slab assembly to have nonzero floor_pt_mass_kg"
