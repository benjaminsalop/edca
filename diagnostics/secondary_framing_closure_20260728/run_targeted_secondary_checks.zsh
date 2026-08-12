#!/usr/bin/env zsh
set -euo pipefail
cd "${0:A:h:h:h}"
PYTHONPATH=. pytest -q tests/test_secondary_member_takeoff.py tests/test_secondary_beam_floor_load_path.py tests/test_secondary_member_classification.py tests/test_secondary_member_serviceability.py tests/test_secondary_member_ltb.py
PYTHONPATH=. python diagnostics/secondary_framing_closure_20260728/build_closure.py
