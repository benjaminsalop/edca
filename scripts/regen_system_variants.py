"""Rebuild the derived family/variant parquet+schema files and the
system_families/system_variants aliases, after the ec_cip_flatplate 9m
catalog addition. Does not touch materials/occupancies (convert_static_sources)
since those are unrelated to this change.
"""

from edca_code.scripts.setup.parquets import (
    convert_derived_outputs,
    convert_legacy_system_aliases,
)

if __name__ == "__main__":
    convert_derived_outputs()
    convert_legacy_system_aliases()
    print("Done.")
