#!/usr/bin/env python3
"""Emit an annotated observation export with validation exclusions applied."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
from scripts.observation_mapping.validation_exclusions import apply_exclusions, read_exclusion_mapping

if len(sys.argv) != 4:
    raise SystemExit(f"usage: {sys.argv[0]} INPUT.csv VALIDATION_EXCLUSION_MAPPING.csv OUTPUT.csv")
source, mapping, output = map(Path, sys.argv[1:])
apply_exclusions(pd.read_csv(source), read_exclusion_mapping(mapping)).to_csv(output, index=False)
