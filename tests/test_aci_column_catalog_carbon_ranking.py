"""Live regression guard: the ACI gravity-column catalog (18x18/19x19/20x20/
21x21/22x22, all reinforcement variants) must never rank a larger section
ahead of 18x18in on real production embodied carbon for any protected case's
governing demand, with the practical-minimum option left off.

This test exists because of a defect found and fixed during this change: an
earlier reinforcement-ratio choice for the newly added 19x19/20x20/21x21in
families (1.0/2.0/3.0%) included the bare ACI 318 minimum (1.0%), which
made a *larger, more lightly reinforced* 19x19in section win on real
embodied carbon over the existing, unchanged 18x18in@2.4% row -- because
rebar's embodied-carbon intensity per unit volume is roughly 20x concrete's,
so "smaller cross-section" does not always mean "lower carbon" once
reinforcement content is allowed to vary independently of size. That
inversion silently changed UCSB and Zeitz's live selection away from
18x18in, which the static `validated_column_golden.json` fixture (a
snapshot-vs-snapshot consistency check, not a live pipeline re-run -- see
its own docstring) would not have caught. The reinforcement-ratio set was
corrected to {2.0, 2.4, 3.0}%, which keeps every new-size candidate above
18x18in@2.4% on real carbon (see COLUMN_CATALOG_GAP_EXPERIMENT.md's
correction note). This test makes that guarantee explicit and permanent,
using the *real* production carbon function
(edca_code.scripts.core.takeoff.bom_per_m2_from_system_row +
edca_code.scripts.core.carbon.compute_assembly_carbon_from_bom), not a proxy
and not a static fixture comparison.

CATALOG-GENERATION INVARIANT (do not violate when adding future rows):
adding a geometrically LARGER section to this catalog CAN legitimately
change carbon ranking versus a smaller existing section, because
reinforcement ratio -- not just cross-sectional area -- materially affects
embodied carbon (rebar's carbon intensity per unit volume is roughly 20x
concrete's). Carbon ranking is therefore NOT guaranteed monotonic in
section size, and this test suite does not force it to be. What IS
required of any new row: it must not change carbon-first selection for a
case whose selection is currently protected/validated, which this test
checks live, directly, against whatever the current catalog actually
contains -- not by pinning ranking to be size-monotonic.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from edca_code.scripts.core import carbon as carbon_mod
from edca_code.scripts.core import takeoff as takeoff_mod
from edca_code.scripts.core.assembly_summary import _select_column_schedule
from edca_code.scripts.code_checks.rc_axial_capacity import aci_tied_column_axial_capacity

REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL = REPO_ROOT / "inputs" / "canonical"


def _load_aci_gravity_pool() -> pd.DataFrame:
    variants = pd.read_csv(CANONICAL / "column_variants.csv")
    materials_df = pd.read_csv(CANONICAL / "materials.csv").set_index("material_id")
    rows = variants[variants["column_family_id"].astype(str).str.startswith("aci_gravity_column")]

    seen: set[tuple[str, float]] = set()
    records: list[dict] = []
    for _, row in rows.iterrows():
        w_ft, d_ft = float(row["column_width"]), float(row["column_depth"])
        rebar_ft2 = float(row.get("rebar_volume") or 0.0)
        ag_ft2 = w_ft * d_ft
        rho = rebar_ft2 / ag_ft2
        key = (str(row["column_family_id"]), round(rho, 6))
        if key in seen:
            continue
        seen.add(key)
        f_ck = float(materials_df.loc[row["material_concrete_id"], "concrete_f_ck"]) * 0.00689476
        f_yk = float(materials_df.loc[row["material_rebar_id"], "steel_fy"]) * 6.89476
        cap = aci_tied_column_axial_capacity(
            width_m=w_ft * 0.3048, depth_m=d_ft * 0.3048,
            f_c_mpa=f_ck, f_y_mpa=f_yk, reinforcement_ratio=rho,
        )
        bom_row = pd.Series({
            "component": "column", "concrete_volume": ag_ft2, "rebar_volume": rebar_ft2,
            "material_concrete_id": row["material_concrete_id"], "material_rebar_id": row["material_rebar_id"],
            "unit": "imperial", "unit_system": "imperial", "quantity_basis": "per_linear_m",
        })
        bom = takeoff_mod.bom_per_m2_from_system_row(bom_row)
        carbon_total = carbon_mod.compute_assembly_carbon_from_bom(bom, materials_df).get("totals", {}).get("total", 0.0)
        records.append({
            "system_family": row["column_family_id"], "column_family_id": row["column_family_id"],
            "system_variant": row["column_variant_id"], "column_variant_id": row["column_variant_id"],
            "column_width": w_ft, "column_depth": d_ft,
            "section_dim_unit": "ft", "unit_system": "imperial", "unit": "imperial",
            "material_family": "concrete",
            "material_concrete_id": row["material_concrete_id"], "material_rebar_id": row["material_rebar_id"],
            "concrete_volume": ag_ft2, "rebar_volume": rebar_ft2,
            "axial_design_capacity_kn": cap.capacity_kn,
            "axial_capacity_source": "rc_code_calculated_aci_tied",
            "carbon_per_m2": carbon_total,
            "axial_capacity": cap.nominal_kn * 0.224809,
        })
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def aci_pool() -> pd.DataFrame:
    if not (CANONICAL / "column_variants.csv").exists():
        pytest.skip("canonical column catalog not present in this checkout")
    pool = _load_aci_gravity_pool()
    if pool.empty:
        pytest.skip("no aci_gravity_column rows found")
    return pool


def _diagnostic(pool: pd.DataFrame, previous_id: str, context: str) -> str:
    ranked = pool.sort_values("carbon_per_m2")
    winner = ranked.iloc[0]
    prev_rows = pool[pool["system_family"] == previous_id]
    prev = prev_rows.sort_values("carbon_per_m2").iloc[0] if not prev_rows.empty else None
    lines = [
        f"[{context}] Catalog-ranking regression: a low-reinforcement "
        f"intermediate section now displaces the protected selection.",
        f"  previous selected catalog ID : {previous_id}",
        f"  newly selected catalog ID    : {winner['system_family']} "
        f"({winner['column_variant_id']})",
        f"  new section: {winner['column_width']*12:.1f}in x {winner['column_depth']*12:.1f}in, "
        f"rho={winner['rebar_volume']/winner['concrete_volume']:.4f}, "
        f"concrete_volume={winner['concrete_volume']:.4f} ft2/lm, "
        f"rebar_volume={winner['rebar_volume']:.5f} ft2/lm, "
        f"carbon={winner['carbon_per_m2']:.2f}",
    ]
    if prev is not None:
        lines.append(
            f"  previous section: {prev['column_width']*12:.1f}in x {prev['column_depth']*12:.1f}in, "
            f"rho={prev['rebar_volume']/prev['concrete_volume']:.4f}, "
            f"concrete_volume={prev['concrete_volume']:.4f} ft2/lm, "
            f"rebar_volume={prev['rebar_volume']:.5f} ft2/lm, "
            f"carbon={prev['carbon_per_m2']:.2f}"
        )
    lines.append(
        "  Full ranked pool (family, rho, Ag ft2, carbon):\n" + "\n".join(
            f"    {r.system_family:<28} rho={r.rebar_volume/r.concrete_volume:.4f} "
            f"Ag={r.concrete_volume:.4f} carbon={r.carbon_per_m2:.2f}"
            for r in ranked.itertuples()
        )
    )
    return "\n".join(lines)


def test_18x18_is_globally_lowest_carbon_aci_gravity_candidate(aci_pool):
    ranked = aci_pool.sort_values("carbon_per_m2")
    winner_family = ranked.iloc[0]["system_family"]
    assert winner_family == "aci_gravity_column_18x18", _diagnostic(
        aci_pool, "aci_gravity_column_18x18", "global ranking",
    )


@pytest.mark.parametrize(
    "name,uls_kpa,demand_storeys,span_m,storey_height_m,bays_x,bays_y",
    [
        ("MKA-D ground demand", 5.84136, 7, 9.0001344, 3.7, 7, 7),
        ("UCSB ground demand", 169.834 / (9.99 ** 2 * 2), 2, 9.99, 5.83, 3, 3),
        ("Zeitz ground demand", 2542.803 / (9.99 ** 2 * 4), 4, 9.99, 3.35, 4, 5),
    ],
)
def test_protected_case_demand_still_selects_18x18_with_option_omitted(
    aci_pool, name, uls_kpa, demand_storeys, span_m, storey_height_m, bays_x, bays_y,
):
    best_floor = pd.Series({
        "demand_storeys": demand_storeys,
        "eval_span_x_m": span_m, "eval_span_y_m": span_m,
        "demand_span_m": span_m, "demand_trib_width_m": span_m,
    })
    out = _select_column_schedule(
        aci_pool, uls_area_load_kpa=uls_kpa, best_floor=best_floor,
        total_gfa_m2=1000.0, columns_by_floor=True, storey_height_m_override=storey_height_m,
        grid_config={"column_bays_x": bays_x, "column_bays_y": bays_y},
        # column_min_dimension_m and column_below_grade_levels both omitted (default off)
    )
    selected = out.get("family_summary")
    assert selected == "aci_gravity_column_18x18", (
        f"{name}: selection displaced from protected 18x18in.\n"
        + _diagnostic(aci_pool, "aci_gravity_column_18x18", name)
    )
    assert out.get("column_governing_reason") == "capacity_governed", name


def test_diagnostic_actually_fires_for_a_reintroduced_bare_minimum_row(aci_pool):
    """Proves the guard is a real trip-wire, not a tautology: reintroduce the
    exact defect this test module exists to catch (a 19x19in row at ACI's
    bare 1.0% reinforcement minimum) into a copy of the live pool and confirm
    ranking flips away from 18x18in, with the diagnostic populated as
    specified (previous ID, new ID, quantities, carbon, rho)."""
    poisoned = aci_pool.copy()
    ag_ft2 = (19 / 12.0) ** 2
    rho = 0.010
    rebar_ft2 = rho * ag_ft2
    cap = aci_tied_column_axial_capacity(
        width_m=19 * 0.3048 / 12.0, depth_m=19 * 0.3048 / 12.0,
        f_c_mpa=34.4738, f_y_mpa=413.6856, reinforcement_ratio=rho,
    )
    bom_row = pd.Series({
        "component": "column", "concrete_volume": ag_ft2, "rebar_volume": rebar_ft2,
        "material_concrete_id": "concrete_5000psi", "material_rebar_id": "rebar_60ksi",
        "unit": "imperial", "unit_system": "imperial", "quantity_basis": "per_linear_m",
    })
    bom = takeoff_mod.bom_per_m2_from_system_row(bom_row)
    materials_df = pd.read_csv(CANONICAL / "materials.csv").set_index("material_id")
    carbon_total = carbon_mod.compute_assembly_carbon_from_bom(bom, materials_df).get("totals", {}).get("total", 0.0)
    poisoned_row = pd.DataFrame([{
        "system_family": "aci_gravity_column_19x19", "column_family_id": "aci_gravity_column_19x19",
        "system_variant": "aci_gravity_column_19x19_poisoned", "column_variant_id": "aci_gravity_column_19x19_poisoned",
        "column_width": 19 / 12.0, "column_depth": 19 / 12.0,
        "section_dim_unit": "ft", "unit_system": "imperial", "unit": "imperial",
        "material_family": "concrete",
        "material_concrete_id": "concrete_5000psi", "material_rebar_id": "rebar_60ksi",
        "concrete_volume": ag_ft2, "rebar_volume": rebar_ft2,
        "axial_design_capacity_kn": cap.capacity_kn,
        "axial_capacity_source": "rc_code_calculated_aci_tied",
        "carbon_per_m2": carbon_total,
        "axial_capacity": cap.nominal_kn * 0.224809,
    }])
    poisoned = pd.concat([poisoned, poisoned_row], ignore_index=True)

    ranked = poisoned.sort_values("carbon_per_m2")
    assert ranked.iloc[0]["system_family"] == "aci_gravity_column_19x19", (
        "fixture setup error: poisoned row did not actually win ranking"
    )
    diag = _diagnostic(poisoned, "aci_gravity_column_18x18", "poisoned-pool self-test")
    assert "previous selected catalog ID : aci_gravity_column_18x18" in diag
    assert "newly selected catalog ID    : aci_gravity_column_19x19" in diag
    assert "rho=0.0100" in diag
    assert "carbon=" in diag
