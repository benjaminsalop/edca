"""Add intermediate EC gravity-column sizes to close a catalog-granularity gap.

Context: the only EC gravity column sizes in the catalog are 350x350, 450x450,
550x550 (100mm apart). 350x350 (the smallest) has a real EC2-calculated axial
design capacity of ~3782 kN, which is comfortably above the gravity demand of
every 5-storey, 5m-grid Hafez alternative (~1277-1530 kN, 34-40% utilization)
and every Warneford typology (~1466-2743 kN, 39-73% utilization). With no
smaller catalog option, "smallest carbon-adequate section" selection converges
on 350x350 regardless of real, verified differences in per-floor-system demand
(confirmed via floor_self_weight_kpa varying correctly: 5.4/4.8/3.9 kN/m2 for
Hafez flat/two-way/waffle). This is a catalog-resolution gap, not a demand- or
mapping-computation defect (both were independently verified this session).

This script adds 200x200, 250x250, 300x300mm sizes, each replicating the full
36-row 350x350 template (same reinforcement ratio 3.0571...%, same moment/
slenderness-scenario metadata -- RC axial capacity is computed at runtime via
rc_code_calculated_ec2_braced, not read from these catalog fields, matching
the precedent already established for the ACI gravity-column catalog gap
closure) with only column_width/column_depth/concrete_volume/rebar_volume
scaled to the new cross-section.

KNOWN, DISCLOSED SIDE EFFECT: this family is also used by every Warneford RC
typology (all currently select ec_gravity_column_350x350 too). Some of
Warneford's lighter-demand typologies may now select a smaller, lower-carbon
section. This is an expected consequence of closing a real catalog gap, not
an accidental regression -- but it is a change to a validated/protected case
and must be verified against the golden/frozen-baseline tests before being
treated as final.
"""

import pandas as pd

PATH = "inputs/source/presets/systems/column_systems.csv"
REINFORCEMENT_RATIO = 0.003745 / 0.1225  # 0.0305714285714... (350x350's ratio)


def main() -> None:
    df = pd.read_csv(PATH, low_memory=False)

    template_rows = df[df["column_system_id"] == "ec_gravity_column_350x350"].copy()
    if template_rows.empty:
        raise SystemExit("ec_gravity_column_350x350 template rows not found")

    # 25mm step, matching the existing EC floor-slab catalog's own convention
    # (ec_cip_flatplate_225/250/275/300). 200/250/300 were added in an earlier
    # pass; this run adds the missing 225/275/325 to complete the 25mm-step
    # set from 200 to 325 (350 already exists).
    all_sizes = [200, 225, 250, 275, 300, 325]
    new_sizes_mm = [s for s in all_sizes if not (df["column_system_id"] == f"ec_gravity_column_{s}x{s}").any()]
    if not new_sizes_mm:
        print("All sizes already present; nothing to do.")
        return
    all_new_rows = []
    for size_mm in new_sizes_mm:
        size_m = size_mm / 1000.0
        area_m2 = size_m * size_m
        rebar_vol = round(area_m2 * REINFORCEMENT_RATIO, 6)

        block = template_rows.copy()
        block["column_system_id"] = f"ec_gravity_column_{size_mm}x{size_mm}"
        block["column_width"] = float(size_mm)
        block["column_depth"] = float(size_mm)
        block["concrete_volume"] = round(area_m2, 6)
        block["rebar_volume"] = rebar_vol
        block["notes"] = (
            block["notes"].astype(str)
            + f" Added 2026-08-01 to close a catalog-granularity gap: the smallest "
              f"pre-existing EC gravity column (350x350) is far oversized relative to "
              f"low-rise/short-span gravity demand (e.g. Hafez et al. 2024, ~34-40% "
              f"utilized), so column selection was insensitive to real load "
              f"differences between floor systems. Same reinforcement ratio "
              f"({REINFORCEMENT_RATIO:.4%}) and design-scenario metadata as the "
              f"350x350 template; geometry-scaled only. RC axial capacity is "
              f"computed at runtime (rc_code_calculated_ec2_braced), not read from "
              f"the catalog axial_capacity/moment_capacity fields."
        )
        all_new_rows.append(block)

    new_df = pd.concat(all_new_rows, ignore_index=True)
    out = pd.concat([df, new_df], ignore_index=True)
    out.to_csv(PATH, index=False)
    print("rows before:", len(df), "rows after:", len(out), f"(+{len(new_df)})")

    check_cols = ["column_system_id", "column_width", "column_depth", "concrete_volume", "rebar_volume"]
    print(
        out[out["column_system_id"].str.startswith("ec_gravity_column_2", na=False)
           | out["column_system_id"].str.startswith("ec_gravity_column_3", na=False)][check_cols]
        .drop_duplicates(subset="column_system_id")
        .to_string()
    )


if __name__ == "__main__":
    main()
