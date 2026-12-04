Belizario 2025 control package

- 28 YAML controls: seven RC floor typologies × spans 5.0, 7.5, 10.0, 12.5 m.
- Geometry is taken directly from the supplied Electronic Supplementary Material.
- Published source quantity targets are preserved in each YAML NOTES field.
- `STRUCTURAL_GRID.column_span_m` preserves the exact source column spacing.
- `ONE_WAY_SLAB_MIN_SPAN` preserves the source shortest slab span.
- The controls intentionally use `INCLUDE_LATERAL_SYSTEM: false`; some source schemes
  required shear walls, so use these primarily for gravity/floor quantity comparison.
- The source uses Brazilian NBR design and bespoke floor-by-floor loads. EDCA's EC/office
  settings are a documented approximation, not an exact load reproduction.

CRITICAL CLASSIFICATION:
This supplied ESM is for Belizario-Silva et al. (2025), "Beams unlock large carbon savings
in reinforced concrete structures." It contains 28 detailed hypothetical designs. It is NOT
the Electronic Supplementary Material for the 2024 Journal of Building Engineering paper
containing 53 constructed residential buildings.

Therefore:
- Belizario 2025: useful cross-model/design-level benchmark.
- Belizario 2024 53-building dataset: still the higher-priority empirical validation target.
