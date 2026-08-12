"""Freeze the validated RC-column baselines before column calibration work."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests/fixtures/validated_column_golden.json"


def _component_mass(row: dict[str, str], prefix: str) -> float:
    return sum(
        float(row.get(f"{prefix}_{material}_mass_kg") or 0.0)
        for material in ("concrete", "rebar", "screed", "steel", "timber", "pt")
    )


@pytest.mark.parametrize("golden", json.loads(FIXTURE.read_text()), ids=lambda r: r["case"])
def test_validated_column_baseline_is_frozen(golden: dict[str, object]) -> None:
    """A fixture update is the explicit review point for any behaviour change."""
    rows = list(csv.DictReader((ROOT / str(golden["source"])).open()))
    row = next(
        (
            candidate for candidate in rows
            if candidate["structural_class"] == golden["structural_class"]
            and int(candidate["assembly_id"]) == golden["assembly_id"]
        ),
        None,
    )
    assert row is not None, golden
    assert row["column_variant"] == golden["column_variant"]
    assert float(row["column_concrete_mass_kg"]) == pytest.approx(golden["column_concrete_mass_kg"])
    assert float(row["column_rebar_mass_kg"]) == pytest.approx(golden["column_rebar_mass_kg"])
    assert _component_mass(row, "floor") == pytest.approx(golden["floor_mass_kg"])
    assert _component_mass(row, "primary_beam") + _component_mass(row, "secondary_beam") == pytest.approx(golden["beam_mass_kg"])
    assert _component_mass(row, "column") == pytest.approx(golden["column_mass_kg"])
    assert float(row["total_material_mass_kg"]) == pytest.approx(golden["total_material_mass_kg"])


def test_golden_reconstruction_inputs_are_explicit() -> None:
    """Keep count, dimensions, supported levels, demand, and utilization reviewable."""
    for golden in json.loads(FIXTURE.read_text()):
        assert golden["column_count"] > 0
        assert golden["supported_levels"] > 0
        assert golden["lowest_storey_axial_demand_kn"] > 0
        assert 0 < golden["governing_utilization"] <= 1
        assert len(golden["column_dimensions"]) == 3
