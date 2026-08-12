#!/usr/bin/env zsh
set -euo pipefail
cd "${0:A:h:h:h}"
PYTHONPATH=. python diagnostics/secondary_framing_closure_20260728/build_authoritative_population.py
PYTHONPATH=. pytest -q tests/test_authoritative_validation_population.py tests/test_validation_exclusions.py tests/test_validation_freeze_registry.py tests/test_final_validation_closure.py
PYTHONPATH=. python diagnostics/secondary_framing_closure_20260728/build_closure.py
PYTHONPATH=. python diagnostics/secondary_framing_closure_20260728/build_authoritative_population.py
