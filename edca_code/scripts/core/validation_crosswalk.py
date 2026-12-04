"""Fail-closed projection of reviewed reference observations onto EDCA output.

Only rows explicitly marked ``Verified`` and carrying an exact case, field and
assembly selector are emitted.  Rank, numeric closeness and name similarity
are deliberately unavailable as matching mechanisms.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED = {
    "observation_id", "reference_source", "project_case", "component", "material",
    "reference_quantity", "units", "mapping_status", "edca_case_id", "edca_output_field",
    "assembly_selector_json", "mapping_evidence",
}


def load_crosswalk(path: str | Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    # V3's frozen observation register uses explicit reference-oriented names;
    # retain compatibility with the earlier crosswalk column names without
    # weakening the exact-selector requirement for Verified rows.
    aliases = {
        "source": "reference_source", "project": "project_case",
        "reference_unit": "units",
    }
    for source, target in aliases.items():
        if target not in table.columns and source in table.columns:
            table[target] = table[source]
    missing = REQUIRED - set(table.columns)
    if missing:
        raise ValueError(f"validation crosswalk missing columns: {sorted(missing)}")
    if table["observation_id"].duplicated().any():
        raise ValueError("validation crosswalk observation_id values must be unique")
    return table


def _selector(value: str) -> dict[str, Any]:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid assembly_selector_json: {value!r}") from exc
    if not isinstance(decoded, dict) or not decoded:
        raise ValueError("Verified crosswalk rows require a non-empty assembly_selector_json object")
    if any(key in {"rank", "rank_carbon", "assembly_row"} for key in decoded):
        raise ValueError("assembly selectors may not use rank or row position")
    return decoded


def emit_crosswalk_predictions(
    assemblies: pd.DataFrame,
    crosswalk: pd.DataFrame,
    *,
    case_id: str,
    total_gfa_m2: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return deterministic prediction rows plus the case-specific audit."""
    scoped = crosswalk[crosswalk["edca_case_id"].eq(str(case_id))].copy()
    audit_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for _, rule in scoped.iterrows():
        base = rule.to_dict()
        status = str(rule["mapping_status"])
        if status != "Verified":
            audit_rows.append({**base, "prediction_quantity": None, "emission_status": "not_emitted_unreviewed_mapping"})
            continue
        if not str(rule["mapping_evidence"]).strip():
            raise ValueError(f"{rule['observation_id']}: Verified mapping lacks mapping_evidence")
        field = str(rule["edca_output_field"])
        if field not in assemblies.columns:
            raise ValueError(f"{rule['observation_id']}: EDCA output field not present: {field}")
        selector = _selector(str(rule["assembly_selector_json"]))
        matches = pd.Series(True, index=assemblies.index)
        for column, expected in selector.items():
            if column not in assemblies.columns:
                raise ValueError(f"{rule['observation_id']}: selector field not present: {column}")
            matches &= assemblies[column].fillna("").astype(str).eq(str(expected))
        selected = assemblies[matches]
        if len(selected) != 1:
            raise ValueError(f"{rule['observation_id']}: exact selector matched {len(selected)} assemblies, expected 1")
        mass_per_m2 = pd.to_numeric(selected.iloc[0][field], errors="coerce")
        if pd.isna(mass_per_m2):
            raise ValueError(f"{rule['observation_id']}: selected EDCA field is non-numeric")
        prediction = float(mass_per_m2) * float(total_gfa_m2) / 1000.0
        predictions.append({**base, "prediction_quantity": prediction, "prediction_units": "t", "emission_status": "emitted_verified"})
        audit_rows.append({**base, "prediction_quantity": prediction, "emission_status": "emitted_verified"})
    return pd.DataFrame(predictions), pd.DataFrame(audit_rows)
