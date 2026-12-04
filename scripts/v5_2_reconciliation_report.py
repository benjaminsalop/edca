"""Render V5_2_POPULATION_RECONCILIATION.md and V5_2_FINAL_VALIDATION_FREEZE.md."""
from __future__ import annotations

import csv
import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_v5_2"
CAL = ROOT / "outputs/industry_calibration_v5_2"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pct(v):
    return "—" if v is None else f"{v*100:.1f}%"


def main() -> int:
    disp = list(csv.DictReader((OUT / "V5_2_POPULATION_RECONCILIATION.csv").open(encoding="utf-8-sig")))
    meta = json.loads((OUT / "V5_2_validation_metrics_reconciled.json").read_text())
    m = meta["metrics"]
    retained = [r for r in disp if r["disposition"] == "RETAINED"]
    new = [r for r in disp if r["disposition"] == "NEW IN V5.2"]
    dropped = [r for r in disp if r["disposition"] == "NOT RESTORED"]
    tier_a = [r for r in retained + new if r["final_v5_2_tier"] == "A"]
    tier_b = [r for r in retained + new if r["final_v5_2_tier"] == "B"]

    lines = [
        "# V5.2 population reconciliation", "",
        "How V5.1's published 415-observation population was produced, and how the equivalent "
        "legitimate post-processing was applied to the existing V5.2 analytical outputs. "
        "No analytical case was rerun to *change* a result; the only re-runs were the 29 cases "
        "where the execution optimisation was found not to be proven safe (see "
        "`V5_2_EXECUTION_OPTIMIZATION_AUDIT.md`).", "",
        "## 1. How V5.1 reached 415", "",
        "`scripts/rebuild_v5_1_from_raw_runs.py` builds the population in two deterministic "
        "selection tiers, neither of which consults a reference quantity, residual, APE or carbon:", "",
        "| tier | rule | V5.1 rows |", "|---|---|---|",
        "| **A** | an eligible assembly carrying the exact frozen physical floor/beam/column "
        "tuple; minimum production rank, assembly-ID tie-break | **364** |",
        "| **B** | *component-boundary recovery* — where tier A finds nothing, an eligible "
        "assembly of the same case whose compared component is physically equivalent: the "
        "case's floor kind for a floor quantity, the material named by the requested field for "
        "a beam or column quantity. Whole-assembly totals still require the whole tuple. | **51** |",
        "", "Two further V5.1 behaviours materially affect the count and are reproduced exactly:",
        "",
        "- `pick()` walks the pool in rank order and returns the **first** assembly whose "
        "requested fields are all present and sum > 0, rather than taking the minimum-rank "
        "assembly and then rejecting it for a non-positive quantity;",
        "- rows already comparable under the frozen result keep **first claim** on their "
        "prediction boundary when the duplicate-boundary key is assigned, so a recovery can "
        "never displace an existing comparison.", "",
        "### Mechanisms that contributed nothing to the scored population", "",
        "Inspection of `prediction_provenance` across all 969 V5.1 rows returns only three "
        "values — *frozen typology match* (463), *component-boundary recovery* (79), and "
        "*no V5.1 analytical quantity in this case's outputs* (427). Therefore:", "",
        "| mechanism | contribution to the scored 415 |", "|---|---|",
        "| compatibility-closure recoveries (`outputs/validation_v5_closure`) | **0** |",
        "| historical carryforwards (`V5_1_HISTORICAL_CARRYFORWARD_AUDIT.csv`) | **0** |",
        "| Zeitz / Hafez historical treatment (`V5_1_ZEITZ_*`) | **0** |",
        "| approved bundles | not a recovery mechanism — bundles are multi-field `fields` "
        "entries already present in the frozen reference ledger and are summed inside a tier |",
        "| superseded / reference-side rows | **never scored**, by rule |",
        "| validation-independence exclusions (`leakage_excluded_*`) | **never scored**, by rule |",
        "", "Those artefacts populate the *Complete* workbook, which is a coverage document, "
        "not the scored population. Carrying any of them into V5.2's scored set would import a "
        "non-V5.2 quantity, so none was.", "",
        "## 2. Rules applied to V5.2", "",
        "Tier A and tier B exactly as above, on the **existing** V5.2 raw runs, with every V5.2 "
        "methodology and crosswalk correction preserved:", "",
        "- **R-H** the beamless two-way selection class (flat ≡ drop) applies inside both tiers;",
        "- **R-I / R-J / R-K** crosswalk corrections are applied to the reference ledger before "
        "selection, so a corrected row is matched on its corrected boundary;",
        "- reference-side and validation-independence blanks are **never** recovered;",
        "- **missing analytical coverage is never converted to zero**;",
        "- a row is **never restored merely because it existed in V5.1**.", "",
        "## 3. Final population", "",
        f"| quantity | count |", "|---|---|",
        f"| **Final V5.2 scored observations** | **{meta['scored']}** |",
        f"| of which tier A — current V5.2 analytical prediction | {meta['tier_a']} |",
        f"| of which tier B — deterministic component-boundary reconstruction | {meta['tier_b']} |",
        f"| historical carryforward only | **0** |",
        f"| total reference rows carried (all statuses) | {meta['total_observations']} |",
        "", "### Mapping the original V5.1 415", "",
        "| disposition | n |", "|---|---|",
        f"| retained and scored in V5.2 | {len(retained)} |",
        f"| not restored (legitimately excluded) | {len(dropped)} |",
        f"| **subtotal — the V5.1 415** | **{len(retained) + len(dropped)}** |",
        f"| new in V5.2 (not scored in V5.1) | {len(new)} |",
        f"| **final V5.2 total** | **{len(retained) + len(new)}** |", "",
        "### Evidence separation", "", "| bucket | n |", "|---|---|",
        f"| 1. current V5.2 analytical prediction (tier A) | {len(tier_a)} |",
        f"| 2. deterministic bundle / component-boundary reconstruction (tier B) | {len(tier_b)} |",
        "| 3. historical carryforward only | 0 |",
        f"| 4. legitimately excluded | {len(dropped)} |", "",
    ]

    if dropped:
        lines += ["### Every not-restored row", "",
                  "| source · case · component | V5.1 tier | final V5.2 status | reason |",
                  "|---|---|---|---|"]
        for r in sorted(dropped, key=lambda x: x["v5_1_row"]):
            lines.append(f"| {r['v5_1_row'][:70]} | {r['v5_1_tier']} | `{r['final_v5_2_status']}` | "
                         f"{r['reason'][:150]} |")
        lines.append("")

    if new:
        lines += ["### Every new-in-V5.2 row", "",
                  "| source · case · component | tier | prediction (t) | reason |", "|---|---|---|---|"]
        for r in sorted(new, key=lambda x: x["v5_1_row"]):
            lines.append(f"| {r['v5_1_row'][:70]} | {r['final_v5_2_tier']} | "
                         f"{float(r['final_v5_2_prediction_t']):.1f} | {r['reason'][:120]} |")
        lines.append("")

    lines += ["## 4. Final raw metrics on the frozen population", "", "| metric | value |", "|---|---|",
              f"| observations | {m['observations']} |", f"| cases | {m['cases']} |",
              f"| sources | {m['sources']} |",
              f"| observation MdAPE | {pct(m['observation_mdape'])} |",
              f"| case-balanced MdAPE | {pct(m['case_balanced_mdape'])} |",
              f"| source-balanced MdAPE | {pct(m['source_balanced_mdape'])} |",
              f"| signed bias | {pct(m['signed_bias'])} |",
              f"| within ±10% | {pct(m['within_10'])} |",
              f"| within ±20% | {pct(m['within_20'])} |",
              f"| within ±30% | {pct(m['within_30'])} |", "",
              "### By source", "", "| source | n | MdAPE | bias | ±20% |", "|---|---|---|---|---|"]
    for s, b in sorted(meta["by_source"].items()):
        if b.get("observations"):
            lines.append(f"| {s} | {b['observations']} | {pct(b['observation_mdape'])} | "
                         f"{pct(b['signed_bias'])} | {pct(b['within_20'])} |")
    (OUT / "V5_2_POPULATION_RECONCILIATION.md").write_text("\n".join(lines) + "\n")

    # ── freeze document ────────────────────────────────────────────────────
    files = ["V5_2_validation_comparisons_reconciled.csv", "V5_2_validation_metrics_reconciled.json",
             "V5_2_POPULATION_RECONCILIATION.csv", "V5_2_METHODOLOGY_REPAIR_PREREGISTRATION.md"]
    freeze = ["# V5.2 final validation freeze", "",
              f"Frozen {datetime.now(timezone.utc).isoformat(timespec='seconds')}.", "",
              "The population below is definitive for all V5.2 calibration fitting and all "
              "reported metrics. It was **not** forced to equal V5.1's 415: every difference is "
              "accounted for deterministically in `V5_2_POPULATION_RECONCILIATION.csv`.", "",
              "## Frozen artefacts", "", "| file | sha256 |", "|---|---|"]
    for f in files:
        p = OUT / f
        if p.exists():
            freeze.append(f"| `{f}` | `{sha(p)}` |")
    freeze += ["", "## Frozen population", "",
               f"- **{meta['scored']} scored observations** across {m['cases']} cases and "
               f"{m['sources']} sources, from {meta['total_observations']} carried reference rows",
               f"- tier A (current V5.2 analytical prediction): **{meta['tier_a']}**",
               f"- tier B (deterministic component-boundary reconstruction): **{meta['tier_b']}**",
               "- historical carryforward: **0**",
               f"- legitimately excluded relative to V5.1: **{len(dropped)}**",
               f"- new in V5.2: **{len(new)}**", "",
               "## Raw metrics", "",
               f"observation MdAPE **{pct(m['observation_mdape'])}**, case-balanced "
               f"**{pct(m['case_balanced_mdape'])}**, source-balanced "
               f"**{pct(m['source_balanced_mdape'])}**, signed bias {pct(m['signed_bias'])}, "
               f"±10% {pct(m['within_10'])}, ±20% {pct(m['within_20'])}, ±30% {pct(m['within_30'])}.",
               "", "## Rules in force", "",
               "1. Selection tiers A and B are deterministic and never consult a reference "
               "quantity, residual, APE or carbon.",
               "2. Reference-side and validation-independence blanks are never recovered.",
               "3. Missing analytical coverage is never converted to zero.",
               "4. A row is never restored merely because it existed in V5.1.",
               "5. Development/holdout separation is fixed before fitting: holdouts are "
               "Hawkins, Kumar and UCSB, and are never used to choose a parameter value.", ""]
    (OUT / "V5_2_FINAL_VALIDATION_FREEZE.md").write_text("\n".join(freeze) + "\n")
    print(json.dumps({"scored": meta["scored"], "tier_a": meta["tier_a"], "tier_b": meta["tier_b"],
                      "retained": len(retained), "new": len(new), "not_restored": len(dropped)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
