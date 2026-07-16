"""Regression guard for the floor-variant tie-break nondeterminism found via
obs_id W67 (Warneford "Steel with Hollow slabs 6.6x9.0", secondary_beam):
its mapped model mass changed (154.843867t -> 103.229244t) between two
otherwise-unrelated commits even though structural_class and the
beam/secondary-beam variants were unchanged -- only the winning floor
sub-variant changed (lynx_hc_L100_10 -> lynx_hc_L100_9).

Root cause, confirmed by direct investigation (not assumed): in
build_assembly_rankings (edca_code/scripts/core/assembly_summary.py, floor
selection loop), the best floor sub-variant per (category, type,
support_mode) group was chosen via `grp.sort_values("carbon_per_m2")`
followed by `.iloc[0]`, with no secondary sort key and no explicit stable
`kind`. Confirmed against the real catalog: the lynx_hc_L100 hollowcore
family has 11 sub-variants (different max_span/sdl/ll load ratings of the
identical physical depth) that all share byte-identical carbon_per_m2
(62.252764 -- the same material volume regardless of which load rating is
tabulated), of which 3 (_9, _10, _11) pass feasibility at Warneford's 9.0m
span. carbon_per_m2 alone does not discriminate between them; pandas'
default "quicksort" is not stable, so which tied row lands first is not a
well-defined function of the input alone -- it can depend on incidental
row order upstream, which is exactly the class of defect this task asked
to investigate (unstable sort + tie without an explicit final key).

Five repeated live runs of the real warneford_9.0 manifest on the frozen
commit (dca5420) all independently produced the identical winner
(lynx_hc_L100_9, matching the currently-committed pre-fix behavior) --
i.e. THIS commit's specific row ordering happens to be internally
reproducible run-to-run; the divergence observed historically was between
two different commits/catalog-build states, not true within-process
randomness. That does not make the selection well-specified: the ranking
criterion still does not discriminate the tie, so it remains sensitive to
any incidental, engineering-irrelevant change elsewhere in the pipeline
that shifts row order. The fix (see git history) adds an explicit,
canonical-variant-ID tie-break so the result is provably invariant to
input row order, not merely coincidentally stable for one particular
commit's row ordering.
"""
from __future__ import annotations

import pandas as pd
import pytest


def _old_pattern(grp: pd.DataFrame) -> pd.Series:
    """The pre-fix selection: sort by carbon_per_m2 alone, take the first row."""
    return grp.sort_values("carbon_per_m2").iloc[0]


def _new_pattern(grp: pd.DataFrame) -> pd.Series:
    """The fixed selection: carbon_per_m2, then canonical variant ID, explicit
    stable sort -- mirrors the exact tie-break added to build_assembly_rankings."""
    sort_col = "system_variant" if "system_variant" in grp.columns else "floor_variant_id"
    tagged = grp.assign(_variant_tie_break=grp[sort_col].astype(str))
    return tagged.sort_values(["carbon_per_m2", "_variant_tie_break"], kind="mergesort").iloc[0]


def _tied_hollowcore_rows() -> list[dict]:
    """Reproduces the real defect scenario: 3 catalog sub-variants of one
    physical hollowcore depth (different load ratings only), all sharing
    the identical carbon_per_m2 the real lynx_hc_L100 family has."""
    return [
        {"system_variant": "lynx_hc_L100_11", "carbon_per_m2": 62.252764, "max_span": 2.55, "pass_overall": True},
        {"system_variant": "lynx_hc_L100_10", "carbon_per_m2": 62.252764, "max_span": 2.90, "pass_overall": True},
        {"system_variant": "lynx_hc_L100_9", "carbon_per_m2": 62.252764, "max_span": 3.15, "pass_overall": True},
    ]


def test_old_pattern_selection_depends_on_input_row_order_ie_the_tie_is_unresolved():
    """Proves the pre-fix ranking left a substantive tie unresolved: feeding
    the identical tied candidate set in two different (but equally valid)
    row orders to the exact pre-fix sort pattern selects two DIFFERENT
    winners. A well-specified ranking must not depend on incidental input
    order."""
    rows = _tied_hollowcore_rows()
    order_a = pd.DataFrame(rows)
    order_b = pd.DataFrame(list(reversed(rows)))

    winner_a = _old_pattern(order_a)["system_variant"]
    winner_b = _old_pattern(order_b)["system_variant"]

    # This is the defect: reversing input order (which carries no engineering
    # meaning -- carbon_per_m2 is identical for all three) changes the winner.
    assert winner_a != winner_b, (
        "expected the old pattern's selection to be order-dependent for this tied "
        f"set (both orders selected {winner_a!r}) -- if this assertion fails, the "
        "specific input construction no longer reproduces the tie; the historical "
        "W67 divergence (lynx_hc_L100_10 vs lynx_hc_L100_9, both real tied catalog "
        "rows) is direct evidence the tie is real in production data"
    )


@pytest.mark.parametrize("shuffle_seed", [0, 1, 2, 3, 4])
def test_new_pattern_is_invariant_to_input_row_order(shuffle_seed):
    """After the fix: repeated selection over the same tied candidate set,
    permuted every which way, must always select the identical variant and
    the identical row -- the canonical-variant-ID tie-break, not row order,
    now fully determines the outcome."""
    rows = _tied_hollowcore_rows()
    permuted = pd.DataFrame(rows).sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    winner = _new_pattern(permuted)["system_variant"]
    assert winner == "lynx_hc_L100_10", (
        f"seed={shuffle_seed}: expected the lexicographically-first canonical ID "
        f"among the tied set, got {winner!r}"
    )


def test_tie_break_never_overrides_a_genuine_carbon_difference():
    """The primary engineering ranking criterion (lowest carbon_per_m2) must
    remain the FIRST sort key and always win over the tie-break: a row with
    genuinely lower carbon must be selected regardless of its variant ID."""
    rows = [
        {"system_variant": "zzz_lowest_carbon", "carbon_per_m2": 50.0, "max_span": 3.0, "pass_overall": True},
        {"system_variant": "aaa_higher_carbon", "carbon_per_m2": 62.252764, "max_span": 3.15, "pass_overall": True},
    ]
    for perm in (rows, list(reversed(rows))):
        winner = _new_pattern(pd.DataFrame(perm))["system_variant"]
        assert winner == "zzz_lowest_carbon", (
            "the tie-break must never override a genuine (non-tied) carbon "
            f"difference; got {winner!r}"
        )
