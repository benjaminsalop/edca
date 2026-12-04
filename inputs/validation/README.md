# Observation-level validation crosswalk

`observation_crosswalk.csv` is the sole permitted reference-to-prediction
join contract. An observation is emitted only when it is marked `Verified`
and specifies all of:

- `edca_case_id` — the exact output directory/case identifier;
- `edca_output_field` — an exact mass-per-area output field;
- `assembly_selector_json` — a non-empty exact equality selector for one
  assembly, never `rank`, `rank_carbon`, or `assembly_row`;
- `mapping_evidence` — source/control/output provenance explaining the shared
  quantity boundary.

`Requires manual review` and `Unresolved` records stay visible in the
crosswalk audit but never generate a prediction. The seed was built from the
frozen authoritative reference register and intentionally contains no inferred
selectors. `scripts/build_observation_crosswalk.py` regenerates it
deterministically; manual approved selectors must be maintained separately or
merged into the generated file under review.

For each run, `run_edca.py` writes `industry_calibration.csv` and
`validation_crosswalk_audit.csv` in that run's summary directory when a
crosswalk is available. A multi-control validation job uses
`scripts/consolidate_industry_calibration.py` to produce the root definitive
file; it accepts only emitted Verified rows and rejects duplicate
`observation_id` values.
