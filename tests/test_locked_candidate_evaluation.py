from pathlib import Path

import pandas as pd

from scripts.locked_candidate_evaluation import (
    assert_authoritative_release,
    install_dependencies,
    locate_observation_table,
    metrics,
    read_table,
    release_counts,
    row_transitions,
)


def test_locked_band_uses_signed_error_formula(tmp_path):
    path = tmp_path / "rows.csv"
    pd.DataFrame(
        [
            {
                "obs_id": "A",
                "case_study": "x",
                "component": "floor",
                "material_class": "concrete",
                "ref_mass_t": 100.0,
                "after_prediction_t": 80.0,
                "after_signed_error_pct": 999.0,
                "final_status": "validation_only",
            },
            {
                "obs_id": "B",
                "case_study": "x",
                "component": "floor",
                "material_class": "concrete",
                "ref_mass_t": 100.0,
                "after_prediction_t": 111.0,
                "after_signed_error_pct": 0.0,
                "final_status": "calibration_included",
            },
        ]
    ).to_csv(path, index=False)

    df = read_table(path, status_matrix_path=None)

    assert df.loc[df.obs_id == "A", "signed_error_pct_locked"].iloc[0] == -20.0
    assert bool(df.loc[df.obs_id == "A", "in_band_locked"].iloc[0]) is True
    assert df.loc[df.obs_id == "B", "signed_error_pct_locked"].iloc[0] == 11.0
    assert bool(df.loc[df.obs_id == "B", "in_band_locked"].iloc[0]) is False


def test_metrics_split_calibration_and_validation(tmp_path):
    path = tmp_path / "rows.csv"
    pd.DataFrame(
        [
            {"obs_id": "A", "case_study": "x", "component": "c", "material_class": "m", "ref_mass_t": 100, "after_prediction_t": 100, "after_signed_error_pct": 0, "calibration_status": "validation_only"},
            {"obs_id": "B", "case_study": "x", "component": "c", "material_class": "m", "ref_mass_t": 100, "after_prediction_t": 200, "after_signed_error_pct": 100, "calibration_status": "calibration_included"},
        ]
    ).to_csv(path, index=False)

    out = metrics(read_table(path, status_matrix_path=None))

    assert out["overall"]["in_band"] == 1
    assert out["validation_only"]["in_band"] == 1
    assert out["calibration"]["in_band"] == 0


def test_row_transition_counts():
    base = pd.DataFrame(
        {"obs_id": ["A", "B"], "in_band_locked": [True, False], "signed_error_pct_locked": [0.0, 30.0], "abs_error_pct_locked": [0.0, 30.0]}
    )
    cand = pd.DataFrame(
        {"obs_id": ["A", "B"], "in_band_locked": [False, True], "signed_error_pct_locked": [20.0, 0.0], "abs_error_pct_locked": [20.0, 0.0]}
    )

    transitions = row_transitions(base, cand)

    assert transitions["regressions_newly_out_of_band"] == 1
    assert transitions["improvements_newly_in_band"] == 1
    assert transitions["unchanged_rows"] == 0


def test_authoritative_release_counts_and_metrics():
    root = Path(__file__).resolve().parents[1]
    df = read_table(root / "outputs/calibration_v1/uncalibrated_row_results.csv")

    assert_authoritative_release(df)
    assert release_counts(df) == {
        "total": 98,
        "unique_obs_ids": 98,
        "modeled": 92,
        "calibration": 34,
        "validation_only": 58,
        "excluded": 6,
        "duplicates": 0,
        "missing_obs_ids": 0,
    }
    out = metrics(df)
    assert out["overall"]["in_band"] == 59
    assert out["calibration"]["in_band"] == 20
    assert out["validation_only"]["in_band"] == 39
    assert out["overall"]["mae"] == 20.289928
    assert out["overall"]["median_abs_error"] == 7.58319
    assert out["overall"]["signed_bias"] == -4.327493


def test_boundary_transformed_rows_are_calibration_population():
    root = Path(__file__).resolve().parents[1]
    df = read_table(root / "outputs/calibration_v1/uncalibrated_row_results.csv")
    boundary = df[df["final_status"].eq("included_after_boundary_transformation")]

    assert set(boundary["obs_id"]) == {"W20", "W23", "W48", "W51", "W68", "W71", "H02", "MK04"}
    assert int((boundary["population_locked"] == "calibration").sum()) == 8
    assert int(boundary["modeled_locked"].sum()) == 8


def test_candidate_observation_lookup_does_not_fall_back_to_locked_reference(tmp_path):
    locked = tmp_path / "outputs" / "calibration_v1"
    locked.mkdir(parents=True)
    (locked / "uncalibrated_row_results.csv").write_text("not,a,candidate\n")

    assert locate_observation_table(tmp_path, explicit=None) is None


def test_install_dependencies_uses_offline_editable_install(monkeypatch, tmp_path):
    captured = {}

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(cmd, *, cwd, check=False, env=None):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        return Result()

    monkeypatch.setattr("scripts.locked_candidate_evaluation.run", fake_run)

    result = install_dependencies(tmp_path)

    assert result["exit_status"] == 0
    assert "--no-build-isolation" in captured["cmd"]
    assert "--no-deps" in captured["cmd"]
    assert captured["cwd"] == tmp_path
    assert captured["env"]["PIP_NO_INDEX"] == "1"
    assert captured["env"]["PYTHONUSERBASE"] == str(tmp_path / ".audit_userbase")
