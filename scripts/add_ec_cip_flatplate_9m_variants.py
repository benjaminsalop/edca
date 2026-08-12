"""Add 325/350/375mm ec_cip_flatplate rows to close the documented 8.5m/9.0m
catalog span gap (VALIDATION_FINDINGS.md, Hawkins DLCA). See that file's
notes field for the exact extrapolation basis. One-off script; not part of
the pipeline.
"""

import pandas as pd

PATH = "inputs/source/presets/systems/floor_systems.csv"


def main() -> None:
    df = pd.read_csv(PATH, low_memory=False)

    if (df["floor_system_id"] == "ec_cip_flatplate_325").any():
        print("Rows already present; nothing to do.")
        return

    template = df[df["floor_system_id"] == "ec_cip_flatplate_300"].iloc[0].to_dict()

    specs = [
        # (id, slab_depth_mm, max_span_m, slab_length, slab_width, rebar_volume)
        ("ec_cip_flatplate_325", 325.0, 8.0, 8.0, 8.5, 0.0029075),
        ("ec_cip_flatplate_350", 350.0, 8.5, 8.5, 9.0, 0.0031025),
        ("ec_cip_flatplate_375", 375.0, 9.0, 9.0, 9.5, 0.0033090),
    ]
    new_rows = []
    for fid, depth_mm, span, length, width, rebar_vol in specs:
        row = dict(template)
        concrete_vol = depth_mm / 1000.0
        row["floor_system_id"] = fid
        row["slab_depth"] = depth_mm
        row["overall_depth"] = depth_mm
        row["swt"] = round(concrete_vol * 24.0, 4)
        row["max_span"] = span
        row["slab_length"] = length
        row["slab_width"] = width
        row["concrete_volume"] = concrete_vol
        row["rebar_volume"] = rebar_vol
        row["notes"] = (
            "Expanded EC2 example catalog; depth/span/rebar extrapolated from the "
            "225-300mm family's linear max_span progression (+25mm depth per "
            "+0.5m span) and its near-linear rebar_volume increment, to close "
            "the documented 8.5m/9.0m catalog span gap (VALIDATION_FINDINGS.md, "
            "Hawkins DLCA). NOT independently code-checked against EC2 "
            "punching/moment capacity at this depth -- extrapolation of the "
            "existing catalog pattern, not a new design calculation. "
            "Added 2026-07-31."
        )
        new_rows.append(row)

    new_df = pd.DataFrame(new_rows, columns=df.columns)
    out = pd.concat([df, new_df], ignore_index=True)
    out.to_csv(PATH, index=False)
    print("rows before:", len(df), "rows after:", len(out))
    check_cols = ["floor_system_id", "slab_depth", "max_span", "concrete_volume", "rebar_volume", "swt"]
    print(
        out[out["floor_system_id"].str.startswith("ec_cip_flatplate_3", na=False)][check_cols]
        .drop_duplicates(subset="floor_system_id")
        .to_string()
    )


if __name__ == "__main__":
    main()
