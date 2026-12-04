"""Generate the EC2 RC primary-beam section grid (pre-registered 2026-10-20).

See outputs/rc_beam_fix_20261020/PREREGISTRATION.md, change C1.

The EC catalogue previously held only two primary RC beam sections
(300x650, 350x750), so every RC slab-and-beam assembly was forced onto a
300x650 beam regardless of span.  This appends one row per section of a
b x h grid, copied from the existing ``ec_primary_beam_300x650`` template row
so every metadata column keeps the catalogue's conventions.

Admission is left to the existing EC2 strength/deflection checks
(``_rc_beam_code_passes``) and the control-file span/depth screen:
``max_span`` is set generously and moment/shear capacities are blank, exactly
as the existing generated EC families do.  ``rebar_volume`` keeps the
catalogue-wide 3.18 % convention of every ``ec_*`` beam family (a known,
disclosed over-estimate that this change deliberately does not touch).

Idempotent: previously generated rows are removed before appending.  Existing
rows are copied through as raw text, so they stay byte-identical.

Usage:
    python scripts/generate_ec_rc_primary_beam_grid.py
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

SOURCE = Path("inputs/source/presets/systems/beam_systems.csv")
TEMPLATE_ID = "ec_primary_beam_300x650"
PREFIX = "ec_primary_beam_gen_"

WIDTHS_MM = (250, 300, 350, 400, 450, 500, 600)
DEPTHS_MM = (300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 900)
MIN_ASPECT, MAX_ASPECT = 0.5, 3.0          # h / b
MAX_SPAN_M = 12.0
REBAR_FRACTION = 0.0318                    # existing ec_* catalogue convention

SOURCE_LABEL = "EDCA generated EC2 RC primary-beam section grid (pre-registered 2026-10-20)"
NOTES = (
    "Generated section; admitted only by the EC2 RC beam strength/deflection check "
    "and the control span/depth screen. rebar_volume uses the 3.18% ec_* catalogue "
    "convention. See outputs/rc_beam_fix_20261020/PREREGISTRATION.md."
)


def sections() -> list[tuple[int, int]]:
    return [
        (b, h)
        for b in WIDTHS_MM
        for h in DEPTHS_MM
        if MIN_ASPECT <= h / b <= MAX_ASPECT
    ]


def build_rows(header: list[str], template: dict[str, str]) -> list[dict[str, str]]:
    rows = []
    for b, h in sections():
        row = dict(template)
        area_m2 = (b / 1000.0) * (h / 1000.0)
        row.update({
            "beam_system_id": f"{PREFIX}{b}x{h}",
            "beam_width": f"{float(b)}",
            "beam_depth": f"{float(h)}",
            "flange_width": f"{float(b)}",
            "beam_length": f"{MAX_SPAN_M}",
            "max_span": f"{MAX_SPAN_M}",
            "load_capacity": "",
            "moment_capacity": "",
            "shear_capacity": "",
            "concrete_volume": f"{area_m2:.6f}",
            "rebar_volume": f"{REBAR_FRACTION * area_m2:.6f}",
            "source": SOURCE_LABEL,
            "notes": NOTES,
        })
        rows.append({k: row.get(k, "") for k in header})
    return rows


def main() -> None:
    text = SOURCE.read_text()
    lines = text.splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    id_col = header.index("beam_system_id")

    kept: list[str] = [lines[0]]
    template: dict[str, str] | None = None
    removed = 0
    for line in lines[1:]:
        fields = next(csv.reader([line]))
        row_id = fields[id_col] if len(fields) > id_col else ""
        if row_id.startswith(PREFIX):
            removed += 1
            continue
        if template is None and row_id == TEMPLATE_ID:
            template = dict(zip(header, fields))
        kept.append(line)
    if template is None:
        raise SystemExit(f"template row {TEMPLATE_ID!r} not found in {SOURCE}")
    if not kept[-1].endswith("\n"):
        kept[-1] += "\n"

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=header, lineterminator="\n")
    new_rows = build_rows(header, template)
    writer.writerows(new_rows)

    SOURCE.write_text("".join(kept) + buf.getvalue())
    print(f"removed {removed} previously generated rows; appended {len(new_rows)} rows to {SOURCE}")


if __name__ == "__main__":
    main()
