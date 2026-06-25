# EDCA geometry/carbon figures

Generated figures use `gravity_carbon_per_m2 = floor + primary beam + secondary beam + column`, excluding lateral carbon, unless the filename explicitly says otherwise.

## Baseline typology plots

- `baseline_typologies_carbon_vs_span_overlay.png`
- `individual_baselines/*_carbon_vs_span.png`
- `baseline_component_floor_carbon_vs_span.png`
- `baseline_component_beam_carbon_vs_span.png`
- `baseline_component_column_carbon_vs_span.png`
- `baseline_typologies_mass_vs_span_overlay.png`
- `individual_baselines/*_mass_vs_span.png`

## The six larger plot types

1. `01_optimal_typology_frontier.png`  
   Lowest-gravity-carbon design at each span; useful for showing when the optimal typology switches.

2. `02_carbon_vs_span_by_assembly_family.png` and `02b_carbon_vs_span_by_floor_category.png`  
   Best design in each family/category at each span; useful for comparing scaling behavior.

3. `03_winner_component_breakdown_stacked.png` and `03b_baseline_component_breakdowns/*.png`  
   Floor/beam/secondary beam/column carbon breakdowns.

4. `04_winner_material_carbon_heatmap.png` and `04b_baseline_material_heatmaps/*.png`  
   Material contribution heatmaps across span.

5. `05*_scatter.png` and `05f_frontier_*_vs_span.png`  
   Geometry/depth/tributary-width/column-density relationships with carbon.

6. `06_rank_volatility_selected_families.png` and `06b_rank_heatmap_selected_families.png`  
   How selected families move up/down the carbon ranking as span changes.

## CSV exports

- `combined_summary_assemblies_ranked.csv`
- `01_optimal_typology_frontier_rows.csv`
- `02_best_design_by_family_and_span.csv`
- `02_family_scores.csv`
- `06_rank_volatility_selected_families.csv`
- `top_8_gravity_carbon_by_span.csv`
