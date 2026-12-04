# Observation crosswalk and completed-run coverage audit

## Crosswalk status before a further full run

The authoritative frozen register contains 316 source observations. The new
immutable crosswalk assigns a deterministic `REFV1-*` identity from the
audited source/comparison identity (including its audited prediction cluster),
not from row position.

| Status | Count | Meaning |
|---|---:|---|
| Verified | 0 | No surviving provenance establishes an exact current output selector. |
| Requires manual review | 302 | Numeric reference identity is pinned, but an exact control/field/assembly selector has not been reviewed. |
| Unresolved | 14 | The authoritative register itself records not-modelled/not-comparable/excluded status. |

The full requested table is [observation_crosswalk_audit.csv](observation_crosswalk_audit.csv).
Blank EDCA case/output/scope fields mean **not mapped**, not a wildcard.

## Why the completed run has fourteen prediction sets

The number is an organisational count of controls, not a count of papers or
of reference observations. The fourteen completed output directories are:

| Source/project family | Controls | Count |
|---|---|---:|
| Pierobon | RC, hybrid fireproofing, hybrid charring | 3 |
| Iqbal | concrete, hybrid 3.0 m, hybrid 4.5 m | 3 |
| Liang | concrete, mass timber | 2 |
| Robertson | concrete, timber | 2 |
| Hemmati/Adohi | mass timber | 1 |
| Dodoo | CLT synergy | 1 |
| Al-Najjar | modular CLT | 1 |
| Gu IUC | timber | 1 |

Thus 14 = 3 + 3 + 2 + 2 + 1 + 1 + 1 + 1 across eight project/source
families. It is not evidence of a missing fifteenth paper. The broader
diagnostic inventory separately contains Hafez, SEAOC and Chen-labelled
controls, plus Gu-steel and Hemmati-steel alternatives; none was in this
completed run. The source inventory also uses overlapping labels (for example
Liang/Chen Portland-framework controls), so it cannot support a precise
“15-paper” denominator without a reviewed paper-to-control inventory.

This is therefore a different organisational structure from both the 316-row
authoritative reference register and a paper-level universe. No missing source
has been inferred from the numeral 14.

## Pipeline contract

Future runs now emit `industry_calibration.csv` only for explicit `Verified`
crosswalk records. A verified rule must identify one exact assembly via
catalogue IDs/attributes and one exact material mass field. The runtime raises
an error for an absent field, ambiguous selector, selector using rank/row
position, or a verified rule without evidence. This prevents validation
coverage from increasing through a guess.
