# Secondary-member audit bundle — 2026-07-26

This is a source bundle, not a Git commit. It contains only the secondary
member takeoff investigation plus the isolated UK-UB property ingestion
candidate. It excludes control files, reference workbooks, released outputs,
and unrelated RC work.

## Safety status

- Repository HEAD observed: `e66dd2b`.
- `.git/index.lock` exists and was not deleted. Active Git status processes
  were observed during this audit, so staging/committing was intentionally not
  attempted.
- `explicit_member_layout_sweep.csv` is a copy of the temporary experimental
  result, retained here as a diagnostic only.
- The production quantity multiplier interface was removed from the retained
  secondary-member changes. The only retained production-facing switch is
  `SECONDARY_BEAM_TAKEOFF_MODE`, defaulting to `normalized`.

## Exact files and SHA-256

| SHA-256 | File |
|---|---|
| `d20ab3afe02798cfceee28c61cc507e0847b8fd8fe64a8433bc50324cbb19ff2` | `edca_code/scripts/core/assembly_summary.py` |
| `0be7f1c4958ad160a3d39dd48f234c9f50b9d86757e62dcfb9e402df4460cbbb` | `edca_code/scripts/core/secondary_member_takeoff.py` |
| `c264e671328c45556c57680cefdc2aab2389a8e9570d9dd30eac15fa097cf44b` | `edca_code/scripts/run_edca.py` |
| `ea8ff71cbd0afce45c7a7131924c52d2991cdf7da9cd0ada50a8674227b261a4` | `scripts/secondary_beam_explicit_geometry.py` |
| `8f38cdffe6a621916ee11f278b9442cc79b15bc4d4e3343a6a1817754fcb4113` | `scripts/secondary_beam_layout_experiments.py` |
| `3ee490b4d95af102c18a9cb4634623d8c1debb7515d626bf5fda77d33b90e31a` | `scripts/ingest_uk_ub_properties_candidate.py` |
| `01ab66d3521439e411149d6a0d1059354a7ba5309677030bce7a73000dc7c6a0` | `tests/test_secondary_beam_floor_load_path.py` |
| `19ecc35b7d32cd64f41968884eb19c47111b4e9e6a2597c3b690db5de3ef5210` | `tests/test_secondary_member_takeoff.py` |
| `80a5c0bf88375c6e932e2d0974f67fa28d14dc41ff7d9a6f32a07f04aff21d7f` | `tests/test_ingest_uk_ub_properties_candidate.py` |
| `2acec65ecb8bcc4eba4e160d008942fb01c664a6a3ebbad9501b64962b4db819` | `explicit_member_layout_sweep.csv` |
| `26de228221d5847b697cbb28fd3f59c2e2af296bd316a4aacb8a42ec501e1c0c` | `ub_properties_candidate.csv` |
| `c3867137a980ff86be37256c2cbd0d6a73394e2151ca48ab653cb6f8faf057b0` | `ub_properties_comparison.csv` |

`source_bundle/` is a byte-identical copy of the listed source/test files.

## Tests run

```text
PYTHONPATH=. pytest -q tests/test_ingest_uk_ub_properties_candidate.py \
  tests/test_secondary_member_takeoff.py \
  tests/test_secondary_beam_floor_load_path.py
17 passed

PYTHONPATH=. pytest -q tests/test_assembly_mass_summary.py tests/test_system_filters.py
50 passed (5 pre-existing dtype warnings)
```

## Property-source boundary

The ingestion candidate consumes SCI's official Excel/CSV export of the Steel
for Life Blue Book, `UB / EC3-UKNA / Section properties - Dimensions &
properties`. The official export was fetched only to temporary storage through
SCI's documented export endpoint, then parsed into the two diagnostic CSVs.
The raw workbook is not copied into this repository. The script writes a
separate enriched candidate and a discrepancy CSV; it cannot write the
canonical catalogue.
