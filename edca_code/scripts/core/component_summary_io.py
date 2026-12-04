"""Read already-evaluated components without re-filtering catalogue units.

Structural/code admission remains upstream.  Summary quantities retain their
row-level units; project input units are not an assembly-compatibility filter.
Empty or absent components are unavailable, never a zero-mass prediction.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd


def read_assembly_component_summary(path: Path, *, logger: logging.Logger) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        frame = pd.DataFrame()
        status = "missing_component_summary"
    else:
        try:
            frame = pd.read_csv(path)
            status = "empty_component_summary" if frame.empty else "loaded"
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame()
            status = "empty_component_summary"
    frame.attrs["component_summary_status"] = status
    frame.attrs["component_summary_path"] = str(path)
    if status != "loaded":
        logger.warning("[assembly_input] %s: %s; no prediction supplied", path, status)
    return frame
