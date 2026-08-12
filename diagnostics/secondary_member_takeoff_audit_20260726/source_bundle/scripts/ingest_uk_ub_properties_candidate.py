"""Create a non-production enriched UK-UB catalogue from an authorised SCI export.

The input must be the Excel/CSV export of the Steel for Life Blue Book's
``UB / EC3-UKNA / Section properties - Dimensions & properties`` table.  The
script deliberately does not fetch, redistribute, or modify SCI data.  It
normalises the export, refuses ambiguous designations, and writes a separate
candidate file plus a discrepancy ledger against the canonical catalogue.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


_UB = re.compile(r"(?:UB\s*)?(\d{3,4})\s*[x×]\s*(\d{2,3})\s*[x×]\s*(\d{2,3}(?:\.\d+)?)", re.I)

# Blue Book exports use metric table units.  The aliases allow harmless header
# wording changes but never infer an absent engineering property.
_FIELDS = {
    "designation": ("section designation", "designation", "section"),
    "mass_kg_m": ("mass per metre", "mass", "kg/m"),
    "depth_mm": ("depth of section", "depth", "h"),
    "width_mm": ("width of section", "width", "b"),
    "web_thickness_mm": ("web thickness", "thickness web", "tw"),
    "flange_thickness_mm": ("flange thickness", "thickness flange", "tf"),
    "area_cm2": ("area of section", "area", "a"),
    "iy_cm4": ("second moment y-y", "iy", "i y-y"),
    "iz_cm4": ("second moment z-z", "iz", "i z-z"),
    "wel_y_cm3": ("elastic modulus y-y", "wel y-y", "wel,y"),
    "wel_z_cm3": ("elastic modulus z-z", "wel z-z", "wel,z"),
    "wpl_y_cm3": ("plastic modulus y-y", "wpl y-y", "wpl,y"),
    "wpl_z_cm3": ("plastic modulus z-z", "wpl z-z", "wpl,z"),
    "ry_cm": ("radius y-y", "ry", "r y-y"),
    "rz_cm": ("radius z-z", "rz", "r z-z"),
    "it_cm4": ("torsional constant", "it", "i t"),
    "iw_dm6": ("warping constant", "iw", "i w"),
}


def _header(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def normalise_ub_designation(value: object) -> str:
    """Return ``457x152x52`` or raise for non-UB/ambiguous text."""
    matches = _UB.findall(str(value))
    if len(matches) != 1:
        raise ValueError(f"unrecognised or ambiguous UB designation: {value!r}")
    h, b, m = matches[0]
    mass = str(float(m)).rstrip("0").rstrip(".") if "." in m else m
    return f"{int(h)}x{int(b)}x{mass}"


def _find_column(columns: pd.Index, aliases: tuple[str, ...]) -> str:
    normalised = {_header(c): c for c in columns}
    for alias in aliases:
        target = _header(alias)
        exact = [original for key, original in normalised.items() if key == target]
        if len(exact) == 1:
            return exact[0]
    raise ValueError(f"official export is missing required column (one of: {aliases})")


def _read_source(path: Path, sheet: str | int | None) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, header=None)
        # SCI's own export has a four-row, merged header and continuation
        # designations (e.g. ``457 x 152 x 82`` followed by ``x 74``).
        # Recognise this published shape rather than asking for transcription.
        if raw.shape[1] >= 30 and str(raw.iloc[5, 0]).strip() == "Section designation":
            return _parse_sci_blue_book_export(raw)
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    return pd.read_csv(path)


def _parse_sci_blue_book_export(raw: pd.DataFrame) -> pd.DataFrame:
    names = {
        "Section designation": 0, "Mass per metre": 3, "Depth of section": 4,
        "Width of section": 5, "Web thickness": 6, "Flange thickness": 7,
        "Second moment y-y": 17, "Second moment z-z": 18, "Radius y-y": 19,
        "Radius z-z": 20, "Elastic modulus y-y": 21, "Elastic modulus z-z": 22,
        "Plastic modulus y-y": 23, "Plastic modulus z-z": 24,
        "Warping constant": 27, "Torsional constant": 28, "Area of section": 29,
    }
    records: list[dict[str, object]] = []
    prefix = ""
    for _, row in raw.iloc[10:].iterrows():
        first = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        suffix = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else ""
        if first:
            match = re.search(r"(\d{3,4})\s*[x×]\s*(\d{2,3})", first, re.I)
            if not match:
                continue
            prefix = f"{int(match.group(1))} x {int(match.group(2))}"
            if not suffix.lower().startswith("x"):
                continue
            designation = f"{prefix} {suffix}"
        elif suffix.lower().startswith("x") and prefix:
            designation = f"{prefix} {suffix}"
        else:
            continue
        record = {name: row.iloc[col] for name, col in names.items()}
        record["Section designation"] = designation
        records.append(record)
    return pd.DataFrame(records)


def enrich(source: pd.DataFrame, canonical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = {name: _find_column(source.columns, aliases) for name, aliases in _FIELDS.items()}
    raw = source[list(columns.values())].rename(columns={v: k for k, v in columns.items()}).copy()
    raw = raw.dropna(subset=["designation"])
    raw["ub_designation"] = raw["designation"].map(normalise_ub_designation)
    duplicate = raw[raw["ub_designation"].duplicated(keep=False)]
    if not duplicate.empty:
        raise ValueError(f"duplicate UB designation(s) in official export: {sorted(duplicate.ub_designation.unique())}")
    for col in raw.columns:
        if col not in {"designation", "ub_designation"}:
            raw[col] = pd.to_numeric(raw[col], errors="raise")

    # Explicit SI conversion; retain the published values and their units too.
    out = raw.assign(
        source_mass_kg_per_m=raw.mass_kg_m,
        source_depth_mm=raw.depth_mm,
        source_width_mm=raw.width_mm,
        source_web_thickness_mm=raw.web_thickness_mm,
        source_flange_thickness_mm=raw.flange_thickness_mm,
        source_area_cm2=raw.area_cm2,
        area_m2=raw.area_cm2 * 1e-4,
        depth_m=raw.depth_mm / 1000.0,
        width_m=raw.width_mm / 1000.0,
        web_thickness_m=raw.web_thickness_mm / 1000.0,
        flange_thickness_m=raw.flange_thickness_mm / 1000.0,
        iy_m4=raw.iy_cm4 * 1e-8,
        iz_m4=raw.iz_cm4 * 1e-8,
        wel_y_m3=raw.wel_y_cm3 * 1e-6,
        wel_z_m3=raw.wel_z_cm3 * 1e-6,
        wpl_y_m3=raw.wpl_y_cm3 * 1e-6,
        wpl_z_m3=raw.wpl_z_cm3 * 1e-6,
        ry_m=raw.ry_cm / 100.0,
        rz_m=raw.rz_cm / 100.0,
        it_m4=raw.it_cm4 * 1e-8,
        iw_m6=raw.iw_dm6 * 1e-6,
        source_publisher="SCI / Steel for Life Blue Book",
        source_table="UB EC3-UKNA section properties - dimensions & properties",
        source_design_basis="BS EN 10365:2017; Eurocode 3 UK National Annex",
    )
    c = canonical[canonical["beam_variant_id"].astype(str).str.startswith("uk_ub_")].copy()
    c["ub_designation"] = c["beam_variant_id"].str.extract(r"uk_ub_(\d+x\d+x[\d.]+)", expand=False)
    c = c.dropna(subset=["ub_designation"])
    c = c.drop_duplicates("ub_designation", keep=False)
    joined = out.merge(c, on="ub_designation", how="left", suffixes=("", "_canonical"), validate="one_to_one")
    joined["catalogue_match_status"] = joined["beam_variant_id"].notna().map({True: "matched", False: "missing_in_canonical"})

    comparisons = pd.DataFrame({
        "ub_designation": joined["ub_designation"],
        "beam_variant_id": joined["beam_variant_id"],
        "mass_source_kg_m": joined["mass_kg_m"],
        "mass_canonical_kg_m": pd.to_numeric(joined.get("steel_volume"), errors="coerce") * 7850.0,
        "depth_source_m": joined["depth_m"],
        "depth_canonical_m": pd.to_numeric(joined.get("beam_depth"), errors="coerce"),
        "width_source_m": joined["width_m"],
        "width_canonical_m": pd.to_numeric(joined.get("flange_width"), errors="coerce"),
        "web_source_m": joined["web_thickness_m"],
        "web_canonical_m": pd.to_numeric(joined.get("web_thickness"), errors="coerce"),
        "area_source_m2": joined["area_m2"],
    })
    for name in ("mass", "depth", "width", "web"):
        comparisons[f"{name}_difference_pct"] = 100.0 * (
            comparisons[f"{name}_canonical_{'kg_m' if name == 'mass' else 'm'}"]
            / comparisons[f"{name}_source_{'kg_m' if name == 'mass' else 'm'}"] - 1.0
        )
    return joined, comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Authorised Blue Book Excel/CSV export; never committed.")
    parser.add_argument("--canonical", type=Path, default=Path("inputs/canonical/beam_variants.csv"))
    parser.add_argument("--out", type=Path, required=True, help="Separate candidate enriched CSV.")
    parser.add_argument("--comparison-out", type=Path, required=True)
    parser.add_argument("--sheet", default=None)
    args = parser.parse_args()
    enriched, comparison = enrich(_read_source(args.source, args.sheet), pd.read_csv(args.canonical))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.comparison_out.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(args.out, index=False)
    comparison.to_csv(args.comparison_out, index=False)


if __name__ == "__main__":
    main()
