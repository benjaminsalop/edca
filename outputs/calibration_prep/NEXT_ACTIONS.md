# Continuation checkpoint

**Resume from commit:** `2d1fd7d` plus this checkpoint commit. No code changes this sub-pass —
root cause for the floor_concrete_mass lead is now definitively isolated, but the fix requires
catalog data correction, not code, and real EC2 capacity data is needed before touching it.

## floor_concrete_mass (W01, W33, W53) — ROOT CAUSE FOUND: corrupted catalogue data, not the
## span bug suspected at the last checkpoint

The span-sourcing bug is real (`demand_span_m` does read 6.6 for two-way slab candidates at every
span variant, confirmed) but is **not causally responsible** for the observed error —
`pass_span=True` even against the wrong (6.6m) demand, because `max_span` for every candidate depth
comfortably exceeds 6.6m anyway. The actual reason candidates fail is `pass_total_load=False`, and
that failure is **structural to the catalogue data**, not a code logic defect:

```
inputs/canonical/floor_variants.csv, floor_variant_id starting "ec_cip_twoway":
slab_depth  max_span  ll (kg/m²)  sdl (kg/m²)
0.180       6.9       407.89      203.94
0.200       7.5       254.93      101.97   <- LOWER than 180mm despite being thicker
0.225       9.0       305.91      152.96
0.250       9.4       305.91      152.96   <- identical to 225mm
0.275      10.4       407.89      203.94   <- identical to 180mm
0.300      11.4       407.89      203.94   <- identical to 275mm
```

`ll` (rated live-load capacity) is **non-monotonic with depth** and has duplicated values across
different depths (225mm==250mm, 275mm==300mm==180mm). This is corrupted/mis-assigned catalogue
data, not a bug in the selection logic — no code fix can correct it. Even the thickest available
option (300mm, 4.0 kPa rated LL) is below the 5.0 kPa Assembly/Laboratory occupancy demand, so
`pass_total_load` is `False` for every candidate at every depth, and the model falls back to some
non-obviously-principled default (250mm) rather than a properly ranked "closest to adequate" choice.

**Do not attempt to hand-correct these ll/sdl values without authoritative EC2 two-way slab
capacity tables** — fabricating replacement numbers here would be exactly the kind of unverified
catalogue edit this session has consistently avoided (see the glulam column catalogue decision).
This is a genuine, well-evidenced, documented catalogue defect requiring real source data, not a
same-session fix. Recommend: (a) source real EC2 two-way slab span/depth/capacity tables (a
websearch attempt, similar to how UK UB beam Ixx values were sourced earlier this session, may be
tractable — check `steelforlifebluebook.co.uk`-equivalent EC2 concrete design references), or (b)
flag to the user that this needs manual catalogue engineer review, since it affects potentially
more than just `ec_cip_twoway` (the same generation process may have corrupted other EC concrete
floor family depth series — spot-check `ec_cip_flatplate` similarly before assuming this is isolated
to two-way slabs specifically, since W01 (RC Flat Slab) shows the same symptom).

**Exact next step if resuming this thread:** run the same non-monotonicity check against
`ec_cip_flatplate_*` (implicated by W01) and any other EC concrete floor family with multiple depth
variants, to scope how widespread this catalogue defect is before deciding whether/how to fix it.

```
cd /Users/benjaminsalop/Desktop/Oxford/Research/edca
python3 -c "
import pandas as pd
df = pd.read_csv('inputs/canonical/floor_variants.csv', low_memory=False)
for prefix in ['ec_cip_flatplate','ec_cip_dropflat','ec_pt_flatplate']:
    sub = df[df.floor_variant_id.str.contains('^'+prefix, na=False, regex=True)].drop_duplicates(subset=['slab_depth'])
    print(prefix)
    print(sub[['floor_variant_id','slab_depth','max_span','ll','sdl']].sort_values('slab_depth').to_string(index=False))
    print()
"
```

## Items 1, 2 — unchanged, complete/evidence-exhausted (see commits 84c8be5, 8c69fb9).

## Item 3 (family sweep) — floor_concrete_mass root-caused (catalogue defect, not fixed this
session — see above). `beam_steel_mass` (5 rows) still has the untested point-load-vs-UDL
hypothesis for W18/W21/W49. `floor_rebar_mass` (4 rows) not investigated further. Remaining
families (`beam_rebar_mass`, `column_concrete_mass`, `column_rebar_mass`, `beam_concrete_mass`,
`beam_timber_mass`) not yet triaged in detail.

## Item 4 (secondary-beam residual) — unchanged, deflection ruled out, full reconstruction table
not assembled.

## Item 5 — all 8 manifests fresh as of commit `84c8be5`. 232 tests pass. No code changes this
sub-pass so freshness/test status is unchanged.

## Metrics (unchanged since commit `8c69fb9`)

92 comparable observations, MAE 21.2%, in-band 57.6% (53/92).
