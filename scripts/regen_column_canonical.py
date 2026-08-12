"""Regenerate canonical column tables + system_variants after adding the
intermediate EC gravity-column sizes.
"""

from edca_code.scripts.setup.parquets import (
    convert_derived_outputs,
    convert_legacy_system_aliases,
)

if __name__ == "__main__":
    convert_derived_outputs()
    convert_legacy_system_aliases()
    print("Done.")
