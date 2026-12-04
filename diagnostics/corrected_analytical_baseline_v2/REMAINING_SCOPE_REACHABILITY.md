# Remaining methodology reachability — Corrected Analytical Baseline V2

This is a static scope assessment while the corrected pipeline is running. Counts are from the
historical boundary mapping only (`316` records, `75` currently classed Primary validation) and
are **not** V2 validation results. They must be recomputed from the definitive CSV after the run.

| Limitation | Reachable in production? | Historical validation cases affected | Potentially affected observations (all / primary) | Likely quantity direction | Research significance | Priority |
|---|---|---|---:|---|---|---:|
| Steel beam LTB | Yes, but now fails closed when restraint/LTB data are absent; AISC is not sent to EC3 | Warneford steel/composite systems | 21 / 2 | Eligibility reduction; alternatives can be heavier or unavailable | High: prevents unsupported steel validation claims | 1 |
| Class 4 steel | Yes, but now fails closed | Same steel systems where slender elements occur | subset of 21 / subset of 2; class data not in mapping | Eligibility reduction | High | 1 |
| ACI column N–M interaction and ties | Yes, but bounded ACI gravity axial-only path rejects moment-frame use | UCSB; historical MKA rows require boundary requalification | 9 / 2 | May remove a false code-designed result | High | 1 |
| EC2 second-order slender columns | Yes, now rejected rather than silently sized | Warneford EC column records | 35 / 32 | Eligibility reduction; quantity indeterminate | High | 1 |
| Approximate steel-column buckling inputs | Yes | Steel-frame column alternatives; no primary steel-column material-only record in current mapping | 2 / 0 direct steel material records; mixed column totals are broader | Indeterminate | High | 2 |
| EC flat-plate preliminary longitudinal analysis | Yes, explicitly labelled early-design rather than EC2 analysis provision | Warneford RC/PT flat slabs; UCSB PT-flat-slab frame | 39 / 28 | Indeterminate; affects rebar and possibly depth eligibility | High | 1 |
| Reinforcement zoning, laps and anchorage | Yes | All reinforced concrete/PT systems | 68 / 30 reinforcement or tendon records | Usually increases physical reinforcement versus full-length idealisation only where allowance is insufficient; direction case-specific | High | 2 |
| Timber service class, duration and fire assumptions | Yes | Warneford CLT/glulam and timber-associated alternatives; historical Hawkins/Kumar records are mostly non-primary | 43 / 7 | Indeterminate | High | 2 |
| Lateral demand/drift/stability design | Yes where lateral quantities are included; no full lateral design exists | UCSB wall records; possible other total/system records | 10 / 2 | Indeterminate; can omit or misstate wall/brace demand | Very high scope limitation | 1 |
| Remaining generic preliminary catalog families | Yes | MKA, UCSB and Warneford families in historical mapping | 205 / 70 | Indeterminate | High | 2 |
| Global pre-screening with separately maximised SDL and LL | Yes | Any multi-occupancy project, especially Warneford | 316 / 75 | Conservative candidate removal / potential quantity increase | Medium–high | 2 |

## Interpretation

The corrected run should not be judged against observations that it now intentionally marks
outside implemented scope. In particular, steel-beam comparisons need an AISC/ASCE or EC3-LTB
path with disclosed restraint data, and ACI moment-frame column rows need a real ACI interaction
design path. These are reachability results, not an instruction to fit around the observations.

## Required post-run update

Run `scripts/postprocess_corrected_baseline_v2.py` on the definitive population, then replace the
historical counts in this table with the immutable V2 register counts. Do not carry a historical
inclusion flag forward if the new pipeline reports an eligibility or code-scope failure.
