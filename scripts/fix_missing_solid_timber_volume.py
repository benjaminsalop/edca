"""One-time data-completion fix: populate `timber_volume` for solid-rectangular
timber beam/column catalog rows that have real, sourced geometry (beam_width,
beam_depth) and real, sourced capacity data (moment_capacity/load_capacity from
manufacturer design tables) but a missing `timber_volume`, which excludes them
from takeoff entirely (diag_rejection_reason=no_volume_data).

Convention (matches already-populated sibling rows in the same catalog):
  - beam_length present  -> timber_volume = beam_width * beam_depth * beam_length
    (e.g. stora_enso_lvl_g_s_600x600_beam: 0.6*0.6*19.9 = 7.164, matches catalog)
  - beam_length absent    -> timber_volume = beam_width * beam_depth
    (per-unit-length convention, matches boise_versalam_* rows: 0.29167*1.16667 = 0.34028)

No new engineering data is introduced -- this only derives a field from
geometry already present in the same row.
"""
import pandas as pd


def compute_volume(df: pd.DataFrame) -> pd.Series:
    width = pd.to_numeric(df["beam_width"], errors="coerce")
    depth = pd.to_numeric(df["beam_depth"], errors="coerce")
    length = (
        pd.to_numeric(df["beam_length"], errors="coerce")
        if "beam_length" in df.columns
        else pd.Series(float("nan"), index=df.index)
    )
    area = width * depth
    return area.where(length.isna(), area * length)


def main() -> None:
    changed_log: dict[str, int] = {}

    # ---- source: beam_systems.csv ----
    path = "inputs/source/presets/systems/beam_systems.csv"
    df = pd.read_csv(path, low_memory=False)
    mask = (
        df["section_type"].astype(str).str.lower().eq("solid_rectangular")
        & df["timber_volume"].isna()
        & df["beam_width"].notna()
        & df["beam_depth"].notna()
    )
    vol = compute_volume(df)
    df.loc[mask, "timber_volume"] = vol[mask]
    changed_log[path] = int(mask.sum())
    df.to_csv(path, index=False)

    affected_ids = set(df.loc[mask, "beam_system_id"])

    # ---- canonical: beam_systems.csv / .parquet ----
    for ext in ("csv", "parquet"):
        path = f"inputs/canonical/beam_systems.{ext}"
        d = pd.read_csv(path, low_memory=False) if ext == "csv" else pd.read_parquet(path)
        m = d["beam_system_id"].isin(affected_ids) & d["timber_volume"].isna()
        v = compute_volume(d)
        d.loc[m, "timber_volume"] = v[m]
        changed_log[path] = int(m.sum())
        if ext == "csv":
            d.to_csv(path, index=False)
        else:
            d.to_parquet(path, index=False)

    # ---- canonical: beam_variants.csv / .parquet (matched via beam_family_id) ----
    for ext in ("csv", "parquet"):
        path = f"inputs/canonical/beam_variants.{ext}"
        d = pd.read_csv(path, low_memory=False) if ext == "csv" else pd.read_parquet(path)
        m = d["beam_family_id"].isin(affected_ids) & d["timber_volume"].isna()
        v = compute_volume(d)
        d.loc[m, "timber_volume"] = v[m]
        changed_log[path] = int(m.sum())
        if ext == "csv":
            d.to_csv(path, index=False)
        else:
            d.to_parquet(path, index=False)

    for k, v in changed_log.items():
        print(f"{k}: {v} rows updated")


if __name__ == "__main__":
    main()
