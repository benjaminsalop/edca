# Codex Audit — commit a903570

> Provenance note (added by Claude, not part of the supplied audit text): this
> content was pasted into chat by the user with the instruction to treat it as
> the authoritative Codex audit matrix for commit `a903570`. It is reproduced
> below exactly as supplied, unedited. Per-item repair status (file, commit,
> verification command) is being added in a separate section beneath it as
> repairs land, per the user's instruction, rather than edited into the
> original text.

## Authoritative Codex findings

Use these findings as the repair checklist:

1. Fresh full reproduction was incomplete at audit cutoff.
2. `resync_run_status.csv` is malformed because selected-system fields containing commas are not quoted.
3. Committed raw manifest/output trees are absent.
4. `reproduce.sh` does not regenerate the workbook.
5. Observation coverage is incomplete:
   * 91 uniquely mapped;
   * 6 ambiguous;
   * 6 excluded;
   * 4 unavailable;
   * 16 blank modeled/error fields.
6. Root-cause output still contains:
   * "Not individually root-caused";
   * "not investigated";
   * "remains genuinely open."
7. Hawkins concrete mappings exist, but its total does not reconcile to its mapped components.
8. Zeitz PT geometry separation and spreadsheet contamination fixes pass.
9. Zeitz PT still has no nonzero selected assembly.
10. Workbook formula/value traceability is incomplete.
11. MKA Design D decomposition passes.
12. MKA Designs A–C remain incomplete.
13. UCSB remains incomplete.
14. Warneford remains incomplete.
15. Kumar remains incomplete.
16. No prohibited validation-specific hardcoding was found.

(The remaining instructional sections of the message this audit was pasted in — reproduction requirements, observation status vocabulary, Zeitz PT Path A/B, Hawkins reconciliation, per-case-study requirements, workbook traceability, closure report structure, clean-worktree proof, and final acceptance criteria — are being executed directly rather than duplicated verbatim here; see `VALIDATION_CLOSURE_REPORT.md` for how each is addressed.)

## Repair status (added by Claude as work proceeds)

| # | Finding | Responsible file | Repair | Commit | Verification | Status |
|---|---|---|---|---|---|---|
| 1 | Fresh full reproduction incomplete | `outputs/resync_20260721b/` | Let it finish | — | `tail outputs/resync_20260721b/_progress.log` | See closure report |
| 2 | `resync_run_status.csv` malformed | scripts generating it | Rewrite with `csv.DictWriter`/pandas `to_csv` (proper quoting) | — | `python3 -c "import csv; list(csv.DictReader(open('...')))"` | See closure report |
| 3 | Raw manifest trees absent | `outputs/resync_20260721/raw_runs/` | Populate from completed resync + manifest index | — | `ls outputs/resync_20260721/raw_runs/` | See closure report |
| 4 | `reproduce.sh` doesn't regenerate workbooks | `outputs/resync_20260721/reproduce.sh` | Add workbook-generation step | — | `bash reproduce.sh` | See closure report |
| 5 | Observation coverage / blank fields | `validation_root_causes.csv` | Re-map to closed status vocabulary | — | test asserting enum membership | See closure report |
| 6 | Prohibited status strings remain | `validation_root_causes.csv` | Re-map to closed vocabulary | — | test asserting no prohibited substrings | See closure report |
| 7 | Hawkins total doesn't reconcile | Hawkins observation registry | Investigate & expand components | — | reconciliation CSV | See closure report |
| 9 | Zeitz PT still zero | `control_file_zeitz_pt.yaml` / catalog | Path A/B decision | — | — | See closure report |
| 10 | Workbook traceability incomplete | workbook generation | `validation_workbook_cell_mapping.csv` | — | — | See closure report |
| 12 | MKA A-C incomplete | MKA observations | Decompose | — | — | See closure report |
| 13 | UCSB incomplete | UCSB observations | Expand registry | — | — | See closure report |
| 14 | Warneford incomplete | Warneford workbook/observations | Regenerate + diagnose | — | — | See closure report |
| 15 | Kumar incomplete | Kumar observations | Expand registry | — | — | See closure report |
