import logging

import pandas as pd
import pytest

from edca_code.scripts.core.component_summary_io import read_assembly_component_summary


@pytest.mark.parametrize("contents", [None, "", "\n", "system_variant,unit,pass_overall\n"])
def test_unavailable_component_is_empty_not_zero(tmp_path, contents, caplog):
    path = tmp_path / "summary.csv"
    if contents is not None:
        path.write_text(contents)
    frame = read_assembly_component_summary(path, logger=logging.getLogger(__name__))
    assert frame.empty
    assert frame.attrs["component_summary_status"] == (
        "missing_component_summary" if contents is None else "empty_component_summary"
    )
    assert "no prediction supplied" in caplog.text


def test_units_quantities_and_failed_code_gates_are_preserved(tmp_path):
    path = tmp_path / "summary.csv"
    expected = pd.DataFrame({
        "system_variant": ["metric_composite", "imperial_floor", "failed_floor"],
        "unit": ["metric", "imperial", "metric"],
        "pass_overall": [True, True, False],
        "concrete_volume": [0.15, 0.5, 0.17],
    })
    expected.to_csv(path, index=False)
    actual = read_assembly_component_summary(path, logger=logging.getLogger(__name__))
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs["component_summary_status"] == "loaded"


def test_malformed_nonempty_file_does_not_silently_become_missing(tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text('system_variant,unit\n"unterminated,metric\n')
    with pytest.raises(pd.errors.ParserError):
        read_assembly_component_summary(path, logger=logging.getLogger(__name__))
