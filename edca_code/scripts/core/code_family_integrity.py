"""Code-family integrity for component admission (V5.2 repair R-A).

Before V5.2 the code-family filter in ``run_edca._apply_component_checks`` was
one-sided: it removed ACI/imperial rows from Eurocode runs, but nothing removed
Eurocode-designed rows from ASCE/ACI runs.  An ASCE project could therefore be
issued an EC2-detailed 350 x 350 mm gravity column as its concrete column.

Why concrete only
-----------------
A cast-in-place reinforced or prestressed concrete member is *designed*, not
selected from a manufacturer's range.  Its section, cover, bar series, minimum
dimensions and strength class are generated and verified by EDCA under one
specific concrete code, and ACI 318-19 and EN 1992-1-1 differ throughout:
strength basis (f'c cylinder/psi vs f_ck/MPa), cover tables (ACI 318-19
Table 20.5.1.3.1 vs EN 1992-1-1 4.4.1), bar series (US #3-#18 vs EU 8-40 mm) and
the load-factor basis they are proportioned against (ASCE 7 1.2/1.6 vs
EN 1990 1.35/1.5).  Issuing a member detailed to one code as the deliverable for
a project verified to the other is not a valid design output.

Rolled steel sections and engineered timber, precast and composite products are
*manufactured products with independent product approval*.  They are verified
under the project's own code by EDCA's own steel/timber checks, and the
historical (2026-07/08) model likewise admitted EN/UK sections into ASCE runs
(Kumar SS selected ``uk_hfchs_508x17p5``).  Extending the rule to them would be
a scope change no audit finding supports, so they are exempt.

Nothing in this module is derived from, or tuned against, a validation residual.
The rule reads the project's declared ``CODE_FAMILY`` and the catalogue's own
recorded provenance, and applies identically to every case in the corpus.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

#: Concrete design-code namespaces recognised in the catalogue.
ACI = "ACI"
EC = "EC"
#: Component is not a code-designed cast-in-place concrete member (product,
#: steel section, timber, precast, composite deck, ...) -- always admissible.
PRODUCT = "PRODUCT"

_ACI_TOKENS = {"aci", "asce", "us", "usa", "imperial", "aci318", "ibc"}
_EC_TOKENS = {"ec", "ec2", "eurocode", "en", "en1992", "en1993", "en1994", "en1995", "uk"}


def normalize_project_code_family(value: Any) -> str:
    """Map a project ``CODE_FAMILY`` onto ``ACI`` / ``EC`` (or '' if unset)."""
    token = str(value or "").strip().lower()
    if not token:
        return ""
    if token in _ACI_TOKENS or token.startswith(("aci", "asce", "ibc")):
        return ACI
    if token in _EC_TOKENS or token.startswith(("ec", "en", "euro", "uk")):
        return EC
    return ""


def _clean(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def classify_concrete_design_code(d: pd.DataFrame) -> pd.Series:
    """Return ACI / EC / PRODUCT per row.

    Only cast-in-place concrete rows are classified as ACI or EC.  Priority:

    1. an explicit recorded design code (``rc_column_code_family``,
       ``rc_beam_code_family``, ``code_family``) -- the catalogue's own field;
    2. the catalogue family/variant id namespace (``aci_`` / ``ec_``).

    A concrete row that matches neither stays ``PRODUCT`` (admissible).  The
    rule fails *open* for unclassifiable rows and closed only where the
    catalogue itself declares a conflicting design code.  Unit system is
    deliberately NOT used as evidence: a metric-expressed concrete row is not
    thereby an EN 1992 design, and inferring one would exclude rows the
    catalogue never claimed for either code.
    """
    index = d.index
    out = pd.Series(PRODUCT, index=index, dtype="object")
    if d.empty:
        return out

    material = (
        _clean(d["material_family"]) if "material_family" in d.columns
        else pd.Series("", index=index)
    )
    is_concrete = material.eq("concrete")
    if not is_concrete.any():
        return out

    # 1. explicit recorded design code
    explicit = pd.Series("", index=index, dtype="object")
    for col in ("rc_column_code_family", "rc_beam_code_family", "code_family"):
        if col not in d.columns:
            continue
        vals = _clean(d[col])
        explicit = explicit.where(
            explicit.ne(""),
            vals.map(lambda v: ACI if v in _ACI_TOKENS else (EC if v in _EC_TOKENS else "")),
        )

    # 2. catalogue namespace
    id_parts = [
        _clean(d[c]) for c in
        ("system_family", "system_variant", "floor_family_id", "beam_family_id",
         "column_family_id", "variant_id", "floor_variant_id", "beam_variant_id",
         "column_variant_id")
        if c in d.columns
    ]
    ids = id_parts[0].str.cat(id_parts[1:], sep=" ") if id_parts else pd.Series("", index=index)
    namespace = pd.Series("", index=index, dtype="object")
    namespace = namespace.mask(ids.str.contains(r"(?:^|\s)aci_", regex=True, na=False), ACI)
    namespace = namespace.mask(
        namespace.eq("") & ids.str.contains(r"(?:^|\s)ec_", regex=True, na=False), EC
    )

    resolved = explicit.where(explicit.ne(""), namespace)
    resolved = resolved.where(resolved.ne(""), PRODUCT)
    return out.mask(is_concrete, resolved)


def admissible_mask(d: pd.DataFrame, project_code_family: Any) -> pd.Series:
    """True where the row may enter an assembly for this project's code family.

    Every non-concrete row and every unclassifiable concrete row is admissible.
    A classified concrete row is admissible only when its design code matches
    the project's.  If the project code family is unknown, nothing is excluded.
    """
    project = normalize_project_code_family(project_code_family)
    if d.empty:
        return pd.Series(True, index=d.index, dtype=bool)
    if project not in (ACI, EC):
        return pd.Series(True, index=d.index, dtype=bool)
    codes = classify_concrete_design_code(d)
    return (codes == PRODUCT) | (codes == project)
