# V3 span-routing audit — 6.6 m × 9.0 m rectangular grid

No production code was changed by this audit.

The Warneford controls establish the key fact: all three use
`ONE_WAY_SLAB_MIN_SPAN: 6.6`; only `ONE_WAY_BEAM_MIN_SPAN` changes (6.6, 7.5,
9.0). In production, floor evaluation is called with `span_x_m=beam span=9.0`
and `span_y_m=slab span=6.6`.

| System | Production call path | Inputs received | Governing span treatment | Status |
|---|---|---|---|---|
| One-way slab/deck | `evaluate_and_write_component_catalogs` → `_component_pass_flags` | floor sweep `[6.6]`; evaluator `(9.0,6.6)` | `pass_span` uses `span_req=6.6`; no live plate design routine | Correct for one-way support spacing |
| Hollowcore | same | floor sweep `[6.6]`; evaluator `(9.0,6.6)` | `pass_span=6.6`; V3 product-mass gate may separately reject missing product data | Correct span route; quantity status independent |
| CLT | same | floor sweep `[6.6]`; evaluator `(9.0,6.6)` | `pass_span=6.6`; no live two-way panel routine | Correct span route |
| RC two-way slab | `_evaluate_component_carbon` → `check_ec2_two_way_slab` | `(span_x, max(span_y, governing_bay_span))=(9.0,9.0)` | loses actual 6.6 m dimension | **Bug: pending patch** |
| Waffle slab | `_component_pass_flags` / takeoff | floor sweep `[6.6]`; evaluator `(9.0,6.6)` | no live waffle flexural routine; V3 geometry gate requires layout | No two-way routing calculation exists |
| RC flat plate | flat-plate override and V3 EC2 audit → `check_ec2_flat_plate` | `(9.0, max(6.6,9.0))=(9.0,9.0)` | loses actual 6.6 m dimension | **Bug: pending patch** |
| PT flat plate | PT branch → `check_pt_slab` twice | first 9.0, second `max(6.6,9.0)=9.0` | evaluates 9 m twice, loses 6.6 m | **Bug: pending patch** |

The pending patch deliberately sorts the actual pair once and supplies
`(6.6,9.0)` to every two-way/flat-plate call. It does not alter one-way
system routing or `ONE_WAY_SLAB_MIN_SPAN`.
