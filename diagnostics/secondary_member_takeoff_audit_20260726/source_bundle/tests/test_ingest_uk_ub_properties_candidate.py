import math
from pathlib import Path

import pandas as pd
import pytest

from scripts.ingest_uk_ub_properties_candidate import _read_source, enrich, normalise_ub_designation


def _source():
    return pd.DataFrame([{
        "Section designation": "UB 457 x 152 x 52", "Mass per metre": 52.3,
        "Depth of section": 449.8, "Width of section": 152.4,
        "Web thickness": 7.6, "Flange thickness": 10.9, "Area of section": 66.6,
        "Second moment y-y": 21400, "Second moment z-z": 645,
        "Elastic modulus y-y": 950, "Elastic modulus z-z": 84.6,
        "Plastic modulus y-y": 1100, "Plastic modulus z-z": 133,
        "Radius y-y": 17.9, "Radius z-z": 3.11,
        "Torsional constant": 21.4, "Warping constant": 0.311,
    }])


def _canonical():
    return pd.DataFrame([{
        "beam_variant_id": "uk_ub_457x152x52_1", "steel_volume": 52.3 / 7850,
        "beam_depth": 0.4498, "flange_width": 0.1524, "web_thickness": 0.0076,
    }])


def test_normalises_common_ub_designations():
    assert normalise_ub_designation("UB 457 × 152 × 52") == "457x152x52"
    assert normalise_ub_designation("457x152x52.0") == "457x152x52"


def test_enrichment_converts_blue_book_units_and_compares_catalogue():
    enriched, comparison = enrich(_source(), _canonical())
    row = enriched.iloc[0]
    assert row["beam_variant_id"] == "uk_ub_457x152x52_1"
    assert math.isclose(row["iy_m4"], 21400e-8)
    assert math.isclose(row["wel_y_m3"], 950e-6)
    assert math.isclose(row["iw_m6"], 0.311e-6)
    assert abs(comparison.iloc[0]["mass_difference_pct"]) < 1e-10


def test_rejects_missing_required_property_or_duplicate_section():
    with pytest.raises(ValueError, match="missing required column"):
        enrich(_source().drop(columns=["Warping constant"]), _canonical())
    with pytest.raises(ValueError, match="duplicate UB"):
        enrich(pd.concat([_source(), _source()]), _canonical())


def test_parses_official_blue_book_merged_excel_export_when_available():
    source = Path("/private/tmp/SCI_Blue_Book_UB_EC3_UKNA_export.xlsx")
    if not source.exists():
        pytest.skip("official export is an optional local integration fixture")
    parsed = _read_source(source, None)
    row = parsed[parsed["Section designation"].eq("457 x 152 x 52")].iloc[0]
    assert float(row["Mass per metre"]) == 52.3
    assert float(row["Second moment y-y"]) == 21400
