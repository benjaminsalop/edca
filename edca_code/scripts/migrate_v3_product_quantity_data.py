#!/usr/bin/env python3
"""Populate only frozen, source-identified V3 product evidence.

This is a deterministic catalogue migration, not a calibration procedure.
Unknown products intentionally remain unsupported.
"""
from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FILES = [ROOT / "inputs/canonical/floor_systems.csv", ROOT / "inputs/source/presets/systems/floor_systems.csv"]

# Amendment 01 §1.2 / §4.  The legacy ComFlor rows retain a profile-specific
# sheet volume and grade/gauge identity.  Converting that existing physical
# product quantity using steel density is a deterministic unit migration, not
# a new geometric or calibration assumption.
COMFLOR = {
    "comflor60": {"profile": "ComFlor 60", "depth": .060, "fill": .029},
    "comflor80": {"profile": "ComFlor 80", "depth": .080, "fill": .036},
}

# Coreslab Structures (Orlando), Web Catalog D1.  These are expressly the
# *bare unit* weights; the same table separately identifies its composite
# values as including a minimum 2-inch structural topping.  V3's panel-mass
# field has the bare-panel boundary, so only the former is admissible.
CORESLAB_ORLANDO_BARE_PSF = {6: 47.0, 8: 61.0, 10: 65.0}
PSF_TO_KG_PER_M2 = 4.882427636

# ATEX technical catalogue: bidirectional ATEX 600 moulds.  The 600 mm
# centre-to-centre module is shown in the manufacturer drawing; ``br`` is the
# catalogue's stated average tapered-rib width.  These are new, explicitly
# identified physical variants, never a reinterpretation of the old generic
# ACI/EC waffle outputs.
ATEX_600_WAFFLE = (
    {"id": "atex_600_150", "top": .050, "mould_depth_m": .150, "overall": .200, "rib_width": .079,
     "concrete": .087, "self_weight": 2.18},
    {"id": "atex_600_180", "top": .050, "mould_depth_m": .180, "overall": .230, "rib_width": .103,
     "concrete": .106, "self_weight": 2.65},
)
_IN_TO_M = .0254
_FT3FT2_TO_M3M2 = .3048
ATEX_WAFFLE = (
    *ATEX_600_WAFFLE,
    *({"id": f"atex_650_{str(depth).replace('.', 'p')}", "top": 2*_IN_TO_M,
       "mould_depth_m": depth*_IN_TO_M, "overall": (depth+2)*_IN_TO_M,
       "rib_width": width*_IN_TO_M, "pitch": .650, "concrete": volume*_FT3FT2_TO_M3M2,
       "source_model": "ATEX 650"}
      for depth, width, volume in ((7.125,3.25,.31),(8.25,3.25,.33),(10.25,3.625,.39),(11.75,3.875,.44),(13.75,4.375,.52),(15.75,4.75,.61))),
    *({"id": f"atex_830_{str(depth).replace('.', 'p')}", "top": 2*_IN_TO_M,
       "mould_depth_m": depth*_IN_TO_M, "overall": (depth+2)*_IN_TO_M,
       "rib_width": width*_IN_TO_M, "pitch": 32.625*_IN_TO_M, "concrete": volume*_FT3FT2_TO_M3M2,
       "source_model": "ATEX 830"}
      for depth, width, volume in ((7.875,6.75,.41),(9.875,7,.48),(11.75,7.625,.57),(13.75,8.125,.66))),
)


def _legacy_composite_gauge_mm(df: pd.DataFrame) -> pd.Series:
    """Recover the retained product gauge without treating a layout field as one.

    Most legacy ComFlor records retain the gauge in ``material_steel_id`` and
    in the product key (for example ``..._G0.9``).  A minority have an
    overloaded ``deck_depth`` value (3.5 / 3.75), so that column is only a
    last-resort fallback when its value is physically a sheet thickness.
    """
    material_id = df.get("material_steel_id", pd.Series("", index=df.index)).fillna("").astype(str)
    notes = df.get("notes", pd.Series("", index=df.index)).fillna("").astype(str)
    from_material = pd.to_numeric(
        material_id.str.extract(r"(?:^|_)steel_([0-9]+(?:\.[0-9]+)?)$")[0], errors="coerce"
    )
    from_notes = pd.to_numeric(
        notes.str.extract(r"(?:^|_)G([0-9]+(?:\.[0-9]+)?)(?:_|$)")[0], errors="coerce"
    )
    legacy_depth_mm = pd.to_numeric(
        df.get("deck_depth", pd.Series(index=df.index)), errors="coerce"
    ) * 1000.0
    from_depth = legacy_depth_mm.where(legacy_depth_mm.between(0.4, 3.0))
    return from_material.combine_first(from_notes).combine_first(from_depth)


def _append_atex_600_catalogue_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Add two source-identified two-way waffle geometries once per catalogue."""
    existing = set(df.get("floor_system_id", pd.Series(dtype=str)).fillna("").astype(str))
    records = []
    for data in ATEX_WAFFLE:
        if data["id"] in existing:
            continue
        mould_depth_m = data.get("mould_depth_m")
        overall_depth_m = mould_depth_m + data["top"] if mould_depth_m is not None else data["overall"]
        records.append({
            "component": "floor", "floor_system_id": data["id"], "floor_category": "cast_in_place",
            "floor_type": "waffle_slab", "span_behavior": "two-way", "manufacturer": "ATEX",
            "material_family": "concrete", "construction_method": "cast_in_place",
            "support_condition": "two_way_ribbed", "unit": "metric", "slab_depth": data["top"],
            "rib_depth": overall_depth_m, "overall_depth": overall_depth_m,
            "top_slab_depth": data["top"], "mould_depth_m": mould_depth_m, "rib_width": data["rib_width"],
            "rib_spacing_x": data.get("pitch", .600), "rib_spacing_y": data.get("pitch", .600), "swt": data.get("self_weight"),
            "concrete_volume": data["concrete"], "material_concrete_id": "concrete_30mpa",
            "material_rebar_id": "rebar", "requires_rebar": True, "requires_topping": True,
            "beam_requirements": "none", "can_span_to_columns": True, "can_span_to_walls": False,
            "waffle_published_concrete_volume_m3_per_m2": data["concrete"],
            "source": f"ATEX Formworks Technical Catalogue, {data.get('source_model', 'ATEX 600')} two-way mould (2025)",
            "notes": "Manufacturer geometry and published concrete volume; not derived from legacy synthetic catalogue.",
            "product_quantity_provenance": f"{data.get('source_model', 'ATEX 600')} manufacturer two-way waffle mould geometry and concrete volume",
        })
    if not records:
        return df
    return pd.concat([df, pd.DataFrame(records)], ignore_index=True, sort=False)

def migrate(path: Path) -> None:
    df = pd.read_csv(path, low_memory=False)
    df = _append_atex_600_catalogue_rows(df)
    for col in ("deck_profile_id", "deck_gauge_mm", "deck_profile_depth_m", "deck_sheet_mass_kg_per_m2",
                "deck_flute_fill_m3_per_m2", "panel_mass_kg_per_m2", "product_quantity_provenance"):
        if col not in df:
            df[col] = pd.NA
    floor_type = df["floor_type"].fillna("").astype(str).str.lower()
    ids = df["floor_system_id"].fillna("").astype(str).str.lower()
    # Remove values produced by the previous broad depth-only migration: a
    # nominal depth alone is not a manufacturer panel-mass source and would
    # erase void, topping, and grout boundaries.  Do not disturb any later,
    # explicitly sourced panel-mass record.
    prior = df["product_quantity_provenance"].fillna("").astype(str).str.contains(
        "EDCA preregistered manufacturer hollowcore nominal-depth/self-weight lookup", regex=False
    )
    df.loc[prior, "panel_mass_kg_per_m2"] = pd.NA
    df.loc[prior, "product_quantity_provenance"] = pd.NA
    for key, data in COMFLOR.items():
        mask = floor_type.eq("composite_deck") & ids.str.contains(key, regex=False)
        unit = df.get("unit", pd.Series("metric", index=df.index)).fillna("metric").astype(str).str.lower()
        volume_unit = df.get("volume_unit", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
        # The retained legacy sheet volume is m3/m2 only for metric rows.  Do
        # not apply a metric density conversion to ft3/ft2 data.
        metric_sheet_volume = mask & ~unit.isin({"imperial", "ft"}) & ~volume_unit.eq("ft3")
        df.loc[mask, "deck_profile_id"] = data["profile"]
        # Prefer the retained steel product identity.  ``deck_depth`` is
        # overloaded in some old records and is usable only when it passes the
        # physical sheet-thickness range check in _legacy_composite_gauge_mm.
        df.loc[mask, "deck_gauge_mm"] = _legacy_composite_gauge_mm(df).loc[mask]
        df.loc[mask, "deck_profile_depth_m"] = data["depth"]
        df.loc[mask, "deck_flute_fill_m3_per_m2"] = data["fill"]
        steel_volume = pd.to_numeric(df.get("steel_volume", pd.Series(index=df.index)), errors="coerce")
        df.loc[metric_sheet_volume, "deck_sheet_mass_kg_per_m2"] = steel_volume.loc[metric_sheet_volume] * 7850.0
        df.loc[mask, "product_quantity_provenance"] = (
            "Concrete: EDCA Preregistration Amendment 01 §1.2 ComFlor manufacturer volume table; "
            "sheet: legacy profile-and-gauge-specific steel_volume converted at 7850 kg/m3"
        )
    coreslab = floor_type.eq("hollowcore") & ids.str.startswith("coreslab_hc_", na=False)
    # The product IDs are exact depth families (coreslab_hc_6in_n3, etc.).
    # Do not use a generic nominal-depth lookup for a different manufacturer.
    for depth_in, psf in CORESLAB_ORLANDO_BARE_PSF.items():
        mask = coreslab & ids.str.startswith(f"coreslab_hc_{depth_in}in", na=False)
        df.loc[mask, "panel_mass_kg_per_m2"] = psf * PSF_TO_KG_PER_M2
        # Legacy 6in rows stored the D1 composite 72 psf value despite their
        # separately modelled topping/screed.  Keep structural self-weight on
        # the same bare-unit boundary as panel_mass.
        df.loc[mask, "swt"] = psf
        df.loc[mask, "max_span"] = pd.NA
        df.loc[mask, "product_quantity_provenance"] = (
            f"Coreslab Structures (Orlando) Web Catalog D1: {depth_in}-inch CS bare unit "
            f"weight {psf:g} psf ({psf * PSF_TO_KG_PER_M2:.3f} kg/m2); "
            "catalogue separately labels composite values as including minimum 2-inch topping"
        )
    # FP McCann's manufacturer table explicitly gives bare hollowcore self
    # weight and a load-dependent span for each live-load column (with 1.5
    # kN/m2 finishes).  Retain its tabulated structural values and remove the
    # legacy static max-span shortcut; detailed table routing is required for
    # final selection.
    fp = floor_type.eq("hollowcore") & ids.str.startswith("fpmccann_hc_", na=False)
    fp_weights = {"150": 2.36, "150h": 3.02, "200": 2.98, "250": 3.62,
                  "260": 3.47, "300": 3.99, "350": 4.41, "400": 4.77,
                  "450": 5.36, "500": 5.92}
    fp_spans = {
        "150": [7.5,7.5,7.5,7.5,7.5,7.1,6.6,5.8,5.2,4.5],
        "150h": [7.5,7.5,7.5,7.5,7.4,6.9,6.4,5.6,5.1,4.4],
        "200": [10,9.9,9.7,9.2,9,8.4,7.9,7,6.3,5.4],
        "250": [12.5,11.7,11.3,10.9,10.5,9.8,9.3,8.2,7.5,6.4],
        "260": [13,12.5,12,11.5,11,10.5,10,8.5,8,7],
        "300": [14.6,14.3,14.1,13.6,13.3,12.5,11.9,10.7,9.7,7.9],
        "350": [16,15,14.9,14.7,14.5,14.2,13.2,12,10.8,9.5],
        "400": [17,17,17,16.3,15.7,15.1,14.4,13.1,12.1,10.5],
        "450": [17,17,17,17,16.5,16.2,15.2,14,13,11.3],
        "500": [18,18,18,18,18,17.2,16.5,15,13.9,12],
    }
    for suffix, swt_kn_m2 in fp_weights.items():
        mask = fp & ids.str.endswith(f"_{suffix}", na=False)
        df.loc[mask, "panel_mass_kg_per_m2"] = swt_kn_m2 * 1000.0 / 9.80665
        df.loc[mask, "max_span"] = pd.NA
        df.loc[mask, "hollowcore_load_span_table_json"] = json.dumps({
            "source": "FP McCann Flooring 2025 p.15", "finishes_kN_m2": 1.5,
            "live_load_kN_m2": [0.75,1.5,2,2.5,3,4,5,7.5,10,15],
            "clear_span_m": fp_spans[suffix],
        })
        df.loc[mask, "product_quantity_provenance"] = (
            "FP McCann Flooring 2025 p.15: bare hollowcore self weight; "
            "published span table is load-dependent and assumes unit self-weight plus 1.5 kN/m2 finishes"
        )
    df.to_csv(path, index=False)


if __name__ == "__main__":
    for file in FILES:
        migrate(file)
