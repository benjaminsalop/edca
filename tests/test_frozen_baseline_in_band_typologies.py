"""Freezes every currently in-band (comparable=True, in_band=True) observation
in validation_final_results.csv as a regression baseline.

Added 2026-07-22 (semantic-mapping completion pass), per explicit instruction
to freeze validated in-band typologies -- including UCSB floor/wall/column
concrete+reinforcement, MKA Design D slab, Warneford two-way slab and
hollowcore -- while NOT freezing anything semantically mismatched or newly
found out-of-band.

Deliberately excluded, even though the master task named them:
  - UCSB floor concrete/rebar (UC01/UC02): newly discovered this pass as
    +76.4%/-76.6% out of band (a stale reference-workbook raw-dump cell,
    corrected -- see VALIDATION_CLOSURE_REPORT.md 11th pass). NOT in-band;
    freezing it would falsely certify a known-bad result.
  - UCSB column rebar (UC08): comparable=True but in_band=False (+10.30%)
    per the pipeline's own classification, despite the older, un-decomposed
    "UCSB now ~+/-6%" project memory. Only column_concrete (UC07) is
    genuinely in-band.

If any of these values drift, either the pipeline regressed, or the drift is
a deliberate improvement -- in which case this fixture should be updated
alongside the change that caused it, not silently rewritten.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

RESULTS_PATH = Path(__file__).resolve().parent.parent / "outputs" / "resync_20260721" / "validation_final_results.csv"

# observation_id -> (reference_value, modeled_value, signed_error_pct), all as floats.
# Frozen 2026-07-22 from validation_final_results.csv (final full 19-control run,
# commit 46caa77 + semantic-mapping-completion pass).
FROZEN_IN_BAND = {
    "W03": (154.0, 154.0266, 0.0172727272727285),
    "W04": (23.0, 24.642788999999997, 7.142560869565203),
    "W07": (826.0, 874.1909089999999, 5.834250484261491),
    "W09": (154.0, 154.0266, 0.0172727272727285),
    "W10": (23.0, 24.642788999999997, 7.142560869565203),
    "W11": (2731.0, 2731.2000000000003, 0.0073233247894644),
    "W12": (40.0, 38.946374, -2.634065000000003),
    "W14": (154.0, 154.0266, 0.0172727272727285),
    "W15": (23.0, 24.642788999999997, 7.142560869565203),
    "W17": (120.0, 116.74112366666668, -2.715730277777778),
    "W20": (30.0, 28.418169666666667, -5.2727677777777755),
    "W23": (35.0, 28.418169666666667, -18.805229523809523),
    "W25": (89.0, 74.71717166666667, -16.048121722846435),
    "W29": (3755.4, 3755.4, 0.0),
    "W30": (143.957, 144.71946, 0.5296442687747066),
    "W31": (133.0875, 131.2416, -1.3869822485207102),
    "W32": (19.408594, 20.997406, 8.186126207802587),
    "W34": (89.902, 97.083531, 7.988177126204081),
    "W35": (959.816682, 880.3041323333333, -8.284139165093892),
    "W36": (87.983196, 91.69552566666664, 4.219362145774571),
    "W37": (133.0875, 131.2416, -1.3869822485207102),
    "W38": (19.408594, 20.997406, 8.186126207802587),
    "W39": (3072.6, 2731.2000000000003, -11.1111111111111),
    "W42": (133.0875, 131.2416, -1.3869822485207102),
    "W43": (19.408594, 20.997406, 8.186126207802587),
    "W45": (119.775, 116.74112366666668, -2.532979614555073),
    "W46": (150.325, 153.56416533333334, 2.1547748766561425),
    "W48": (26.0, 27.823665666666667, 7.014098717948719),
    "W51": (30.0, 27.823665666666667, -7.254447777777777),
    "W54": (102.42, 97.083531, -5.21037785588753),
    "W59": (3755.4, 3072.6, -18.181818181818183),
    "W62": (120.311, 110.2794, -8.338057201752124),
    "W63": (17.545, 17.64365366666667, 0.5622893511921762),
    "W65": (119.7745, 116.74112366666668, -2.5325727373801072),
    "W68": (27.12, 29.033115, 7.054258849557514),
    "W71": (27.12, 29.033115, 7.054258849557514),
    "H01": (64.8, 58.651999999999994, -9.48765432098766),
    "MK07": (2002.838741, 1809.2485714285715, -9.665789142603195),
    "H11": (90.6, 91.42005333333331, 0.9051361295069912),
    "UC05": (209.618875, 209.597787, -0.0100601627596712),
    "UC06": (20.706492, 20.699079, -0.0358003663778474),
    "UC07": (47.980944, 46.803243499999994, -2.4545171516425506),
    "W78": (171.0, 139.49883933333334, -18.42173138401559),
    "W79": (154.0, 154.0266, 0.0172727272727285),
    "W80": (23.0, 24.642788999999997, 7.142560869565203),
    "W82": (42.0, 41.992182666666665, -0.0186126984127031),
    "W83": (63.0, 57.070833666666665, -9.411375132275134),
    "W84": (125.0, 122.73136033333331, -1.8149117333333376),
    "W86": (30.0, 28.418169666666667, -5.2727677777777755),
    "W89": (133.0875, 131.2416, -1.3869822485207102),
    "W90": (19.408594, 20.997406, 8.186126207802587),
    "W92": (42.06002, 41.992182666666665, -0.1612869735519309),
    "W93": (62.59, 57.070833666666665, -8.817968259040322),
    "W96": (26.0, 27.823665666666667, 7.014098717948719),
    "W100": (20.348475, 17.64365366666667, -13.292501444620944),
    "W102": (42.06002, 41.992182666666665, -0.1612869735519309),
    "W103": (62.59, 57.070833666666665, -8.817968259040322),
    "W106": (27.12, 29.033115, 7.054258849557514),
    "MK09": (34.41540092922799, 28.984908, -15.779252907634914),
}

# Sanity checks over the frozen set's shape -- catch accidental truncation/corruption.
EXPECTED_COUNT = 59
EXPECTED_DATASETS = {"Warneford": 52, "UCSB": 3, "Hawkins": 2, "MKA": 2}

NOT_IN_BAND = {"UC01", "UC02", "UC08"}  # explicitly must NOT appear in FROZEN_IN_BAND


@pytest.fixture(scope="module")
def current_results() -> dict[str, dict[str, str]]:
    with open(RESULTS_PATH, newline="") as f:
        return {row["observation_id"]: row for row in csv.DictReader(f)}


def test_frozen_set_shape():
    assert len(FROZEN_IN_BAND) == EXPECTED_COUNT
    assert NOT_IN_BAND.isdisjoint(FROZEN_IN_BAND)


@pytest.mark.parametrize("observation_id", sorted(FROZEN_IN_BAND))
def test_observation_still_matches_frozen_baseline(observation_id, current_results):
    assert observation_id in current_results, f"{observation_id} missing from validation_final_results.csv entirely"
    row = current_results[observation_id]

    assert row["comparable"] == "True", f"{observation_id} is no longer comparable=True"
    assert row["in_band"] == "True", f"{observation_id} is no longer in_band=True"

    expected_ref, expected_modeled, expected_pct = FROZEN_IN_BAND[observation_id]
    assert float(row["reference_value"]) == pytest.approx(expected_ref, rel=1e-9), (
        f"{observation_id} reference_value drifted: expected {expected_ref}, got {row['reference_value']}"
    )
    assert float(row["modeled_value"]) == pytest.approx(expected_modeled, rel=1e-6), (
        f"{observation_id} modeled_value drifted: expected {expected_modeled}, got {row['modeled_value']} "
        "-- if this is a deliberate model improvement, update this fixture alongside the change"
    )
    assert float(row["signed_error_pct"]) == pytest.approx(expected_pct, rel=1e-4, abs=1e-4), (
        f"{observation_id} signed_error_pct drifted: expected {expected_pct}, got {row['signed_error_pct']}"
    )


@pytest.mark.parametrize("observation_id", sorted(NOT_IN_BAND))
def test_known_out_of_band_observations_not_falsely_frozen(observation_id, current_results):
    """UC01/UC02 (newly discovered stale-cache defect) and UC08 (column rebar,
    comparable but not in_band despite older project-memory belief) must stay
    excluded from the frozen set until their status genuinely changes."""
    if observation_id not in current_results:
        pytest.skip(f"{observation_id} not present in current results")
    row = current_results[observation_id]
    is_in_band = row["comparable"] == "True" and row["in_band"] == "True"
    assert not is_in_band, (
        f"{observation_id} is now comparable=True/in_band=True -- if this is a genuine, verified fix, "
        "move it into FROZEN_IN_BAND above (with its new values) rather than leaving this test to fail silently"
    )
