"""Regression fixtures for already validated structural typologies."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "tests/fixtures/validation_freeze_registry.json"
RAW = ROOT / "outputs/final_validation/resync_reproduction"


def test_freeze_registry_is_backed_by_committed_raw_outputs():
    records = json.loads(REGISTRY.read_text())
    assert records
    for rec in records:
        path = RAW / rec["case"] / "summary_assemblies_ranked_mass.csv"
        rows = list(csv.DictReader(path.open()))
        row = next((r for r in rows if r["structural_class"] == rec["structural_class"] and int(r["assembly_id"]) == rec["assembly_id"]), None)
        assert row is not None, rec
        assert row["floor_variant"] == rec["floor_variant"]
        raw_sum = 0.0
        for field, expected in rec["raw_fields"].items():
            assert float(row[field]) == pytest.approx(expected, rel=rec["tolerance_fraction"])
            raw_sum += float(row[field])
        assert raw_sum / rec["normalization_divisor"] == pytest.approx(
            rec["normalized_validation_result"], rel=rec["tolerance_fraction"]
        )
