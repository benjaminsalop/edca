# Zeitz mass-timber disappearance — production-path finding

Inspected output root: `outputs/summaries/zeitz_mass_timber`.

The batch invoked `setup/control_files/control_file_zeitz_mass_timber.yaml` and
completed process execution, but wrote no assembly mass summary or validation
line items because `build_assembly_rankings()` generated zero rows.

## First divergence

`ONE_WAY_BEAM_MIN_SPAN: 60.0` is imperial, so the live control normalization
passes **18.288 m** to primary-beam eligibility.  In the production path:

`run_edca._component_pass_flags()` → `_span_capacity_m()` → `pass_span`

converts the catalog's 58 ft maximum timber beam rating to 17.6784 m and marks
it ineligible.  No timber beam has both a material take-off and a rating that
passes 18.288 m, hence `_prep(beams_df, passing_only=True)` is empty and
`build_assembly_rankings()` has no `beam_materials` to iterate.

Runtime evidence from `outputs/summaries/zeitz_mass_timber`:

| Stage | Count / value |
|---|---:|
| floor candidates after material filter | 1,968 |
| primary beam candidates | 10,175 |
| primary beams with `pass_overall=True` | 0 |
| primary beam demand span | 18.288 m |
| last previously selected run's beam demand span | 8.5344 m |
| complete assemblies | 0 |

The prior selected result was not a valid 60 ft primary-beam case: it checked
the primary beam at the 28 ft slab-panel span.  Reinstating that behavior, or
changing the control to 58 ft, would conceal the catalog/control incompatibility
rather than restore a valid production assembly.  This is therefore a
production-visible catalog eligibility failure, not a workbook-name mapping or
silent extractor omission.

No case-specific fallback or copied historical output is permitted.  The batch
runner must report this failure explicitly; an authentic ≥60 ft source catalog
candidate (or a source-supported geometry correction) is required before Zeitz
MT can legitimately produce a complete assembly.
