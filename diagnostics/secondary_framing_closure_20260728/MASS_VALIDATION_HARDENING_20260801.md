# Targeted mass-validation hardening pass

## Signed convention

All errors use `1 - EDCA_mass / reference_mass`: positive is undersized and
negative is oversized. Carbon was not used.

## Accepted mapping correction

The mapping now treats a source row marked both `OPTION TOTAL` and
duplicate/correlated as a **derived consistency check**. Its raw reference
mass, EDCA mass, and signed error remain in `AUTHORITATIVE_VALIDATION_POPULATION.csv`,
but it cannot enter metrics, fitting, or cross-validation. This is a universal
observation-mapping rule; it has no project-name condition.

The existing combined-frame mappings were audited. The live comparisons for
MKA `Steel Beams and Columns`, Kumar `Wide Flange Sections`, and Hawkins
`Hot-rolled section` already sum the three relevant EDCA fields: primary beam,
secondary beam, and column mass. Genuine `Columns` rows remain column-only.

| Baseline | Scored | MAE | Median AE | Signed bias | In band |
|---|---:|---:|---:|---:|---:|
| Before derived-total rule | 154 | 28.57% | 19.93% | -15.47% | 50.0% |
| After derived-total rule | 132 | 21.42% | 11.45% | -7.29% | 56.8% |

All 22 removed scoring rows are Warneford option totals whose child component
rows are separately observed. No modeled or reference quantity changed.
Warneford's scored MAE changes 26.52% -> 16.53%; no other author changes.

## Requested typology audits

### PT tendons

The available Warneford tendon observations contradict the stated high-mass
premise: EDCA is **undersized**, not oversized.

| Case | Reference t/level | EDCA t/level | Signed error |
|---|---:|---:|---:|
| Warneford PT 6.6 | 57.000 | 37.342 | +34.49% |
| Warneford PT 7.5 | 68.280 | 48.773 | +28.57% |
| Warneford PT 9.0 | 79.660 | 56.889 | +28.58% |

`check_pt_slab` computes tendon area from load balancing, converts mm2/m to
m3/m with `1e-6`, and the takeoff converts that raw volume to mass using the
selected PT material. The audit found no strand-area, density, tendon-count,
length, anchorage, floor-replication, or effective-prestress unit conversion
common to these observations. UCSB's cited residual is a mild-rebar row, MKA
combines concrete and strand without a separable reference, and Zeitz is a
per-bay total with no live PT assembly; these cannot validate a universal
tendon correction. No empirical multiplier or production change is justified.

### Secondary steel

The disclosed geometry/section reconciliation is retained in
`LENGTH_SECTION_PACKAGE_DECOMPOSITION.csv`. The reference quantities cannot
be reconstructed into member count, total length, and kg/m; the residual is
an undisclosed package/scope quantity, not demonstrated enumeration or
replication error. The relevant Warneford secondary rows remain explicit
boundary exclusions. No production quantity change is justified.

### Composite-deck concrete

The composite takeoff explicitly calculates `above_deck + deck_flutes`
volume before density conversion. The selected S350 rows declare total
concrete volumes consistent with that decomposition, so there is no evidence
of gross-depth use, double topping, or reversed deck-void subtraction. The
three Warneford composite slab errors remain -39.26%, which is a source/model
boundary or catalog-selection residual, not a confirmed arithmetic defect.

### Hollowcore concrete

The three Warneford hollowcore slab errors are -20.97%, -20.97%, and -20.97%.
The reference does not separately disclose topping, joint grout, closures,
bearing strips, diaphragm pours, or perimeter/opening closures. Adding any
of those quantities would be an unexplained typology allowance, so no
production component was added.

## Regression evidence and recommendation

`21 passed`: authoritative-population/exclusion mapping, composite geometry,
PT slab load-balancing, and secondary-member takeoff tests.

No previously valid physical case became worse because no production mass
calculation changed. The only metric change is removal of duplicate derived
totals. Keep empirical factors out of production for PT tendon, secondary
steel, composite concrete, and hollowcore concrete until a source establishes
a comparable physical boundary. The remaining need is source-specific
validation exclusion (secondary framing) or a clearly labelled empirical
typology factor supported by independent, comparable references.
