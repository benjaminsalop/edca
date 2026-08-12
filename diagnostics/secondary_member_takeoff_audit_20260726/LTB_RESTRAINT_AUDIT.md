# Composite-deck construction restraint audit

The floor candidate identifies S350 deck but does not encode deck direction,
fastener schedule, side-lap schedule, or a verified restraint stiffness/force
path. Therefore it cannot support a production claim of either discrete or
continuous LTB restraint by itself.

## Named sequences

| stage | load on secondary beam | restraint conclusion | model status |
|---|---|---|---|
| A: erected, deck absent | beam self weight only | full span may be unrestrained | needs erection analysis; not wet-stage R1 |
| B: deck placed/sparsely fixed | beam + deck self weight | positive attachment may provide partial lateral restraint, but no stiffness/strength metadata are available | unsupported; no spacing credited |
| C: deck fully fixed before pour | beam + deck + wet concrete + 0.75 kPa | continuous restraint can be defensible only if deck crosses the beam and is regularly attached | conditional opt-in, needs deck orientation/fixing evidence |
| D: cured slab | final actions | composite slab restraint is a distinct finished-stage condition | not a bare-steel LTB check |

The construction article at steelconstruction.info states that shot-fired pins
are normally used to secure decking and identifies 300 mm end / 600 mm
intermediate pin spacings. SCI's haunched-composite-beam guidance states that
profiled deck can restrain upper flanges where it crosses beams and is attached
regularly, but offers little restraint when parallel. This catalogue lacks the
metadata needed to establish either condition.

## Consequence for the initial sweep

The original R1 result incorrectly compared an LTB resistance with the
**final-stage** member moment. The corrected C1/C2/R1 comparison uses the
wet-stage ULS moment. Its aggregate increase over C2/R0 is 1.000--1.301
(median 1.007) across the 27 layouts, rather than the prior 1.33--1.93 range.
The earlier larger number is retained only as `C0` `final_action_counterfactual`;
it is not construction-stage evidence.
