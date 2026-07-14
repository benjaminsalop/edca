from copy import copy
from pathlib import Path
import re

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd


SOURCE_DIR = Path(
    "/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/"
    "Benjamin Salop - MSc Materials/Reports and Presentations/"
    "Tool Documentation and Validation"
)
OUTPUT_DIR = Path("/Users/benjaminsalop/Desktop/Oxford/Research/edca/outputs/mass_validation_fixes")
UCSB_SUMMARY = Path("/Users/benjaminsalop/Desktop/Oxford/Research/edca/outputs/edca_run_ucsb/summary_assemblies_ranked.csv")


FILES = {
    "warneford": SOURCE_DIR / "Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx",
    "ucsb": SOURCE_DIR / "UCSB_Comparison_populated.xlsx",
    "structural": SOURCE_DIR / "Structural_BoM_Validation_Comparison_Format_Final.xlsx",
}


def style_audit_sheet(ws):
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="D9E2F3")
    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = Border(bottom=thin)
    widths = {
        "A": 16,
        "B": 22,
        "C": 12,
        "D": 22,
        "E": 28,
        "F": 20,
        "G": 64,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def recreate_audit_sheet(wb, title, headers, rows):
    if title in wb.sheetnames:
        del wb[title]
    ws = wb.create_sheet(title, 0)
    ws.append(headers)
    for row in rows:
        ws.append(row)
    style_audit_sheet(ws)
    return ws


def copy_cell_style(src, dst):
    if src.has_style:
        dst._style = copy(src._style)
    if src.number_format:
        dst.number_format = src.number_format
    if src.alignment:
        dst.alignment = copy(src.alignment)


def row_has_output_materials(ws, row):
    for col in range(23, 29):  # W:AB
        if ws.cell(row, col).value not in (None, ""):
            return True
    return False


def header_map(ws):
    return {
        str(ws.cell(1, col).value).strip(): col
        for col in range(1, ws.max_column + 1)
        if ws.cell(1, col).value not in (None, "")
    }


def quoted_sheet_ref(sheet_name, col, row):
    return f"'{sheet_name}'!{get_column_letter(col)}{row}"


def refresh_sheet_from_csv(wb, sheet_name, csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot refresh {sheet_name}; missing {csv_path}")
    old_index = wb.sheetnames.index(sheet_name) if sheet_name in wb.sheetnames else len(wb.sheetnames)
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
    ws = wb.create_sheet(sheet_name, old_index)
    df = pd.read_csv(csv_path)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False, name=None):
        ws.append([None if pd.isna(value) else value for value in row])
    ws.freeze_panes = "A2"
    return ws


SUMMARY_REF_RE = re.compile(r"!?([A-Z]+)(\d+)")


def summary_row_from_formula(value):
    if not isinstance(value, str) or not value.startswith("="):
        return None
    match = SUMMARY_REF_RE.search(value)
    if not match:
        return None
    return int(match.group(2))


def first_summary_row_in_range(ws, row):
    for col in range(23, 29):  # W:AB
        summary_row = summary_row_from_formula(ws.cell(row, col).value)
        if summary_row is not None:
            return summary_row
    return None


def first_summary_row_in_values(values):
    for value in values:
        summary_row = summary_row_from_formula(value)
        if summary_row is not None:
            return summary_row
    return None


def find_ucsb_validation_row(ws_tool, headers):
    family_col = headers.get("assembly_family")
    variant_col = headers.get("floor_variant")
    support_col = headers.get("floor_support_mode")
    beam_required_col = headers.get("beam_required")
    if not family_col or not variant_col:
        return 48

    preferred = []
    fallback = []
    for row in range(2, ws_tool.max_row + 1):
        family = str(ws_tool.cell(row, family_col).value or "")
        variant = str(ws_tool.cell(row, variant_col).value or "")
        if "pt_flat_10in" not in variant or "primary_beams" in variant:
            continue
        support_mode = str(ws_tool.cell(row, support_col).value or "").strip().lower() if support_col else ""
        beam_required = str(ws_tool.cell(row, beam_required_col).value or "").strip().lower() if beam_required_col else ""
        if family == "Pt Slab + Concrete Columns" and support_mode == "beamless" and beam_required != "true":
            preferred.append(row)
        fallback.append(row)
    if preferred:
        return preferred[0]
    if fallback:
        return fallback[0]
    return 48


def component_from_label(label):
    text = str(label or "").strip().lower()
    if "secondary" in text:
        return "sec_beam"
    if "beam" in text:
        return "beam"
    if "column" in text:
        return "column"
    if "slab" in text or "deck" in text or "screed" in text:
        return "floor"
    return None


def warneford_field_for(label, output_col):
    text = str(label or "").strip().lower()
    component = component_from_label(label)

    if "screed" in text:
        return 25, "floor_screed_mass_per_m2"
    if "tendon" in text:
        return 28, "floor_pt_mass_per_m2"

    if output_col == 23 and component:  # W, concrete
        return output_col, f"{component}_concrete_mass_per_m2"
    if output_col == 24 and component:  # X, rebar
        return output_col, f"{component}_rebar_mass_per_m2"
    if output_col == 26 and component:  # Z, steel
        return output_col, f"{component}_structural_steel_mass_per_m2"
    if output_col == 27 and component:  # AA, wood
        return output_col, f"{component}_timber_mass_per_m2"
    return None, None


def target_material_columns_for_label(label, block_label=None):
    text = str(label or "").strip().lower()
    block = str(block_label or "").strip().lower()
    if not text:
        return []
    if "rebar" in text:
        return [24]
    if "tendon" in text:
        return [28]
    if "screed" in text:
        return [25]
    if "glulam" in text or "clt" in text:
        return [27]
    if "steel" in text or "metal deck" in text:
        return [26]
    if "slab" in text and "clt" in block:
        return [27]
    if ("beam" in text or "column" in text) and "glulam" in block:
        return [27]
    if ("beam" in text or "column" in text) and ("steel" in block or "composite" in block):
        return [26]
    if "slab" in text or "beam" in text or "column" in text:
        return [23]
    return []


def find_summary_row(summary_ws, headers, family_name, floor_variant_contains=None):
    family_col = headers.get("assembly_family")
    floor_col = headers.get("floor_variant")
    if not family_col:
        return None

    for row in range(2, summary_ws.max_row + 1):
        family = str(summary_ws.cell(row, family_col).value or "")
        floor = str(summary_ws.cell(row, floor_col).value or "") if floor_col else ""
        if family != family_name:
            continue
        if floor_variant_contains and floor_variant_contains not in floor:
            continue
        return row
    return None


def summary_row_override_for_block(block_label, summary_ws, headers):
    block = str(block_label or "").strip().lower()
    if "composite steel" in block:
        return find_summary_row(summary_ws, headers, "Composite Deck + Steel Frame", "S350_normal_weight_76")
    if "steel with hollow" in block:
        return find_summary_row(summary_ws, headers, "Hollowcore + Steel Frame", "lynx_hc_L100_11")
    if "steel with clt" in block:
        return find_summary_row(summary_ws, headers, "Clt Floor + Steel Frame", "klh_floor_5s_120mm")
    if "glulam with clt" in block:
        return find_summary_row(summary_ws, headers, "Clt Floor + Timber Frame", "klh_floor_5s_120mm")
    return None


def fix_warneford():
    wb = load_workbook(FILES["warneford"])
    audit = []
    summary_by_sheet = {
        "6.6x6.6": "summary_6_6",
        "6.6x7.5": "summary_7_5",
        "6.6x9.0": "summary_9_0",
    }
    area_m2 = 5690
    for sheet_name in ["6.6x6.6", "6.6x7.5", "6.6x9.0"]:
        ws = wb[sheet_name]
        summary_name = summary_by_sheet[sheet_name]
        summary_headers = header_map(wb[summary_name])
        ws["T1"] = "Weight \n(1 level)"
        ws["U1"] = "Weight \n(3 levels)"
        ws["AN1"] = "Weight Contrast\n(output - reference)"
        ws["AO1"] = "Weight Percent\n(output - reference)"

        block_starts = []
        for row in range(2, ws.max_row + 1):
            if ws.cell(row, 1).value not in (None, ""):
                block_starts.append(row)

        block_children = {}
        for index, start in enumerate(block_starts):
            next_start = block_starts[index + 1] if index + 1 < len(block_starts) else ws.max_row + 1
            children = []
            for row in range(start + 1, next_start):
                if ws.cell(row, 2).value not in (None, "") or row_has_output_materials(ws, row):
                    children.append(row)
            block_children[start] = children

        block_label_by_row = {}
        for index, start in enumerate(block_starts):
            next_start = block_starts[index + 1] if index + 1 < len(block_starts) else ws.max_row + 1
            block_label = ws.cell(start, 1).value
            for row in range(start, next_start):
                block_label_by_row[row] = block_label

        for row in range(2, ws.max_row + 1):
            label = ws.cell(row, 2).value
            block_label = block_label_by_row.get(row)
            has_ref = ws.cell(row, 3).value not in (None, "")
            has_output = row_has_output_materials(ws, row)
            if not has_ref and not has_output:
                continue

            if row in block_children and block_children[row]:
                first = block_children[row][0]
                last = block_children[row][-1]
                for col in range(23, 29):
                    letter = get_column_letter(col)
                    ws.cell(row, col).value = f"=SUM({letter}{first}:{letter}{last})"
                ws.cell(row, 20).value = f"=SUM(T{first}:T{last})"
                ws.cell(row, 21).value = f"=T{row}*3"
                ws.cell(row, 40).value = f"=SUM(AN{first}:AN{last})"
            else:
                old_formulas = {col: ws.cell(row, col).value for col in range(23, 29)}
                for col in range(23, 29):
                    ws.cell(row, col).value = None

                override_summary_row = summary_row_override_for_block(block_label, wb[summary_name], summary_headers)
                for old_col in target_material_columns_for_label(label, block_label):
                    target_col, field_name = warneford_field_for(label, old_col)
                    summary_col = summary_headers.get(field_name)
                    if not target_col or not summary_col:
                        continue
                    summary_row = override_summary_row or summary_row_from_formula(old_formulas.get(old_col))
                    if summary_row is None:
                        summary_row = first_summary_row_in_values(old_formulas.values())
                    if summary_row is None:
                        continue
                    summary_ref = quoted_sheet_ref(summary_name, summary_col, summary_row)
                    ws.cell(row, target_col).value = f"={summary_ref}*{area_m2}/1000"

                ws.cell(row, 20).value = f"=SUM(W{row}:AB{row})"
                ws.cell(row, 21).value = f"=T{row}*3"
                ws.cell(row, 40).value = f'=IF(OR(C{row}="",T{row}=""),"",T{row}-C{row})'
            ws.cell(row, 41).value = f'=IFERROR(AN{row}/C{row},"")'

        audit.append(
            [
                sheet_name,
                "Comparison/output formulas",
                "All populated rows",
                "Corrected mass comparison basis and stale EDCA output links",
                "Child rows now use component-specific mass-per-m2 fields, block rows sum their children, U is T*3, and AN/AO report output minus reference.",
                "Fixed",
                "This removes false errors caused by line items reading total, lateral, or shifted material columns.",
            ]
        )

    audit.append(
        [
            "6.6x9.0",
            "Glulam with CLT slabs",
            "Rows 55-60",
            "Large primary-beam mass remains",
            "The source summary has a timber primary-beam volume that produces about 2,007 t on row 57 against an 84.5 t reference.",
            "Needs model/input fix",
            "Do not hardcode the validation reference into the output. Check the timber primary beam sizing or unit normalization for summary_9_0 row 28, column CC.",
        ]
    )

    recreate_audit_sheet(
        wb,
        "Mass Fix Audit",
        ["Sheet", "Area", "Rows", "Issue", "Change", "Status", "Notes"],
        audit,
    )
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    out = OUTPUT_DIR / "Warneford_Comparison_Regenerated_rowmatched_formulae_FIXED.xlsx"
    wb.save(out)
    return out


def fix_ucsb():
    wb = load_workbook(FILES["ucsb"])
    ws = wb["Sheet1"]
    src = wb["UCSB_Source_Inputs"]
    tool = refresh_sheet_from_csv(wb, "UCSB_tool", UCSB_SUMMARY)
    tool_headers = header_map(tool)
    selected_row = find_ucsb_validation_row(tool, tool_headers)
    validation_area_m2 = 9700 * 0.09290304

    converted_by_note = {}
    converted_by_source_row = {}
    for row in range(2, src.max_row + 1):
        note = src.cell(row, 9).value
        converted = src.cell(row, 10).value
        raw = src.cell(row, 7).value
        unit = src.cell(row, 8).value
        source_row = src.cell(row, 1).value
        if note and isinstance(converted, (int, float)):
            converted_by_note[str(note).strip().lower()] = (converted, raw, unit)
        if isinstance(source_row, int) and isinstance(converted, (int, float)):
            converted_by_source_row[source_row] = (converted, raw, unit)

    component_to_note = {
        3: "Concrete Mat",
        4: "Concrete Mat rebar",
        5: "Floor",
        6: "Floor rebar",
        7: "Wall",
        8: "Wall rebar",
        9: "Column",
        10: "Column rebar",
        11: "Beam",
        12: "Beam rebar",
        13: 14,
        14: 15,
        15: 16,
        16: 17,
    }

    audit = []
    for row, note in component_to_note.items():
        if isinstance(note, int):
            conversion = converted_by_source_row.get(note)
        else:
            conversion = converted_by_note.get(note.lower())
        if conversion is None:
            audit.append(["Sheet1", f"Row {row}", ws.cell(row, 2).value, "No source conversion found", "", "Not changed"])
            continue
        converted, raw, unit = conversion
        old_total = ws.cell(row, 3).value
        old_one_level = ws.cell(row, 4).value
        divisor = None
        if isinstance(old_total, (int, float)) and isinstance(old_one_level, (int, float)) and old_one_level:
            divisor = old_total / old_one_level

        ws.cell(row, 3).value = converted
        if divisor and divisor > 0:
            ws.cell(row, 4).value = converted / divisor

        audit.append(
            [
                "Sheet1",
                f"Row {row}",
                ws.cell(row, 2).value,
                f"Replaced raw {unit} quantity with converted metric tonnes",
                old_total,
                converted,
            ]
        )

    for row in range(3, 17):
        ws.cell(row, 41).value = f'=IF(OR(U{row}="",D{row}=""),"",U{row}-D{row})'
        ws.cell(row, 42).value = f'=IFERROR(AO{row}/D{row},"")'

    output_fields = {
        5: "floor_concrete_mass_per_m2",
        6: "floor_rebar_mass_per_m2",
        7: "lateral_concrete_mass_per_m2",
        8: "lateral_rebar_mass_per_m2",
        9: "column_concrete_mass_per_m2",
        10: "column_rebar_mass_per_m2",
        11: "beam_concrete_mass_per_m2",
        12: "beam_rebar_mass_per_m2",
    }
    for row, field_name in output_fields.items():
        summary_col = tool_headers.get(field_name)
        old_formula = ws.cell(row, 21).value
        if not summary_col:
            audit.append(["Sheet1", f"Row {row}", ws.cell(row, 2).value, f"Missing EDCA field {field_name}", old_formula, "Not changed"])
            continue
        summary_ref = quoted_sheet_ref("UCSB_tool", summary_col, selected_row)
        ws.cell(row, 21).value = f"={summary_ref}*{validation_area_m2}/1000"
        audit.append(
            [
                "Sheet1",
                f"Row {row}",
                ws.cell(row, 2).value,
                f"Repointed tool output to {field_name} on the selected EDCA option row",
                old_formula,
                ws.cell(row, 21).value,
            ]
        )

    audit.append(
        [
            "UCSB_tool",
            f"Row {selected_row}",
            tool.cell(selected_row, tool_headers.get("structural_class", 2)).value,
            "Selected true column-supported PT flat-plate option for UCSB validation",
            "Previous script could select a beam-supported PT slab with RC primary beams",
            tool.cell(selected_row, tool_headers.get("floor_variant", 1)).value,
        ]
    )

    recreate_audit_sheet(
        wb,
        "Mass Fix Audit",
        ["Sheet", "Row", "Component", "Change", "Previous total", "Corrected total"],
        audit,
    )
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    out = OUTPUT_DIR / "UCSB_Comparison_populated_FIXED.xlsx"
    wb.save(out)
    return out


def fix_structural():
    wb = load_workbook(FILES["structural"])
    audit = [
        [
            "Hawkins_DLCA_Comparison",
            "Rows 5-21",
            "Missing or unmapped tool-output categories",
            "No mass values were invented.",
            "Needs model/export mapping",
            "C20/25 concrete, some timber/steel rows, and subtotal rows require output rows or a material-subtotal validation mode.",
        ],
        [
            "Kumar_BoM_Comparison",
            "Rows 14, 16, 21, 42, 52, 66, 70, 85",
            "Residual component-level mass differences",
            "No formula defect found in the comparison columns.",
            "Review model quantities",
            "Largest residuals are concrete/rebar/decking quantities rather than spreadsheet formula errors.",
        ],
        [
            "MKA_CISC_Comparison",
            "Rows 14, 39, 50",
            "Residual slab/topping mass differences",
            "No formula defect found in the comparison columns.",
            "Review model assumptions",
            "Likely slab thickness, PT slab mapping, or topping-slab area assumptions.",
        ],
    ]
    recreate_audit_sheet(
        wb,
        "Mass Fix Audit",
        ["Sheet", "Rows", "Issue", "Workbook change", "Status", "Notes"],
        audit,
    )
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    out = OUTPUT_DIR / "Structural_BoM_Validation_Comparison_Format_Final_FIXED.xlsx"
    wb.save(out)
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [fix_warneford(), fix_ucsb(), fix_structural()]
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
