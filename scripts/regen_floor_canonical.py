"""Regenerate canonical floor tables from the updated source CSV.

One-off script accompanying add_ec_cip_flatplate_9m_variants.py. Also
regenerates system_variants/system_families since those are derived from
all component tables combined.
"""

from edca_code.scripts.setup.loaders import regenerate_component_tables

if __name__ == "__main__":
    paths = regenerate_component_tables("floor")
    print("regenerated:", paths)
