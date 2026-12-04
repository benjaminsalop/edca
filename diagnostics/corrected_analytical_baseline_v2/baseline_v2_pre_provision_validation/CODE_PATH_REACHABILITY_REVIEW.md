# Code-path reachability review — Baseline V2

## Composite deck and waffle geometry

### Finding

The specialised geometry routines are unreachable from the shipped production
floor catalogue.  This is a **data-schema / dead-path defect**, not evidence
that current concrete quantities are necessarily zero or absent: the code
deliberately falls back to legacy `concrete_volume` when its special fields are
not present.

### Call path and gates

`run_edca.py` builds selected assemblies → `core/assembly_summary.py` produces
the component material data → `core/takeoff.py::bom_from_system_row` calculates
the floor concrete quantity.

At `takeoff.py:146-153`, the composite routine is entered only when
`floor_type == "composite_deck"` **and both** `concrete_above_deck_volume` and
`concrete_in_deck_flutes_volume` exist and are non-null.  At `takeoff.py:154-166`,
the waffle routine is entered only when `floor_type == "waffle_slab"` and each
of `top_slab_depth`, `rib_width`, `rib_spacing_x`, and `rib_spacing_y` is
positive; `solid_zone_fraction` is optional and defaults to zero.

`inputs/canonical/floor_systems.csv` has 23,216 rows, including 3,446
`composite_deck` rows and 2,160 `waffle_slab` rows.  It has none of the seven
special-field columns.  All 5,606 affected rows instead have a positive legacy
`concrete_volume`, so the fallback is used for every one of them.

### Scope

No rank-1 system in the fourteen completed V2 cases is composite deck or waffle
slab.  The historical validation configurations affected are the three
Warneford composite cases (6.6, 7.5 and 9.0 m) and eight Hafez waffle controls
(5/10 storeys × 5.0 m or 7.5 m grids).  Those historical outputs are not part
of the completed V2 result and must not be substituted into it.

### Classification

The claim that the *specialised* engines never execute is confirmed.  The claim
that the model has no concrete quantity is not: the documented legacy-volume
fallback is intentional.  A future change needs a design decision: either add
the missing geometry fields and treat them as source data, or remove the dead
geometry branches and explicitly maintain `concrete_volume` as the authoritative
catalogue quantity.

## RC punching and integrity reinforcement

### ACI path

The ACI mechanism is reachable and produces a reinforcement takeoff for valid
generated `aci_rc_flatplate_punch_*` and `aci_pt_flatplate_punch_*` rows.
`run_edca.py:2147-2148` adds the generated candidates.  Its project gate at
`2999-3026` calls `_flat_plate_punching_code_check_rows` (`1475-1600`), which
calls the ACI reinforced punching routines and folds the calculated stud mass
into `rebar_volume` when positive.

The completed Pierobon RC run confirms reachability: it includes three
code-verified `aci_rc_flatplate_punch_9in` assemblies and two code-verified
`aci_pt_flatplate_punch_9in` assemblies (ranks 5, 7, 10, 14 and 15).  They are
not the rank-1 prediction retained in the freeze, but they are real output
alternatives.  Historical MKA Design D and UCSB are also the stated ACI
flat-plate validation systems, but were not rerun in this V2 output set.

### EC2 path

`code_checks/ec2_flatplate.py:270-323` calculates only the bare-concrete EC2
punching comparison (`vEd` against `vRd,c`) and returns `punching_pass`.  It
does not size, count, or include EC2 punching reinforcement.  Thus an EC2
flat-plate candidate that fails this gate is rejected rather than provisioned.
The completed V2 outputs contain EC two-way slab winners (Iqbal concrete,
Liang concrete and Robertson concrete), not an EC flat-plate winner; the
directly affected validation family remains the historical EC flat-slab cases,
especially Warneford RC flat slabs and Hafez flat-slab controls.

### Integrity reconstruction

`code_checks/slab_reinforcement_reconstruction.py` is explicitly opt-in and
non-production.  It states at lines 29-33 that it supplies ACI 318 structural
integrity reinforcement and reuses the stud routine, and at lines 42-44 that
`run_edca.py` does not import it.  Repository search finds imports only in its
tests.  The missing integrity provision therefore affects all production ACI
flat-plate quantities, including the Pierobon alternatives above and historical
MKA D/UCSB paths; it does not affect the current rank-1 retained prediction.

### Classification

ACI punching-stud provision is implemented and reachable.  EC2 provision and
production integrity-rebar reconstruction are genuine unimplemented
capabilities, not calibration issues.  They must remain separate future
engineering changes, after this milestone, rather than being fitted through
validation residuals.
