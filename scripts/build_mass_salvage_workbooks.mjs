import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const root = process.cwd();
const outDir = `${root}/outputs/mass_validation_salvage_v2`;
const prior = `${root}/outputs/mass_validation_fixes`;

function csvRows(text) {
  const lines = text.trim().split(/\r?\n/);
  const parse = (line) => { const a=[]; let s="", q=false; for(let i=0;i<line.length;i++){const c=line[i]; if(c==='"'){if(q&&line[i+1]==='"'){s+='"';i++;}else q=!q;}else if(c===","&&!q){a.push(s);s="";}else s+=c;} a.push(s); return a; };
  const headers=parse(lines[0]);
  return lines.slice(1).map(line=>Object.fromEntries(headers.map((h,i)=>[h,parse(line)[i]??""])));
}
function col(n){let s=""; while(n>0){const r=(n-1)%26;s=String.fromCharCode(65+r)+s;n=Math.floor((n-1)/26);} return s;}
function tableMatrix(rows) {
  const headers=["Study row","Option","Component","Comparison status","Reference t","Uncalibrated t","Calibrated t","Uncalibrated signed %","Calibrated signed %","Acceptance","Calibration / validation","Case ID","Assembly ID","Notes"];
  return [headers,...rows.map(r=>[r.study_row_id,r.option,r.component,r.comparison_status,Number(r.reference_mass_t)||null,Number(r.uncalibrated_edca_mass_t)||null,Number(r.calibrated_edca_mass_t)||null,Number(r.uncalibrated_signed_error_pct)||null,Number(r.calibrated_signed_error_pct)||null,r.acceptance_status,r.calibration_validation_status,r.selected_case_id,r.selected_assembly_id,r.notes])];
}
function writeTable(sheet, matrix) {
  const end=`${col(matrix[0].length)}${matrix.length}`;
  sheet.getRange(`A1:${end}`).values=matrix;
  sheet.getRange(`A1:${col(matrix[0].length)}1`).format={fill:"#1F4E78",font:{color:"#FFFFFF",bold:true},wrapText:true};
  sheet.getRange(`A1:${end}`).format.wrapText=true;
  sheet.getRange(`E2:I${matrix.length}`).format.numberFormat="0.000";
  sheet.getRange(`A1:${end}`).format.autofitColumns();
  sheet.getRange(`A1:${end}`).format.autofitRows();
  sheet.freezePanes.freezeRows(1);
}
async function exportWorkbook(source, target, study, edits, rawInputs) {
  const wb=await SpreadsheetFile.importXlsx(await FileBlob.load(source));
  for(const edit of edits){
    const sh=wb.worksheets.getItem(edit.sheet);
    if(edit.formula) sh.getRange(edit.cell).formulas=[[edit.formula]];
    else sh.getRange(edit.cell).values=[[edit.value ?? null]];
  }
  const raw=wb.worksheets.getOrAdd("Mass Raw Inputs");
  raw.getRange("A1:D8").clear({applyTo:"all"});
  raw.getRange(`A1:D${rawInputs.length}`).values=rawInputs;
  raw.getRange("A1:D1").format={fill:"#1F4E78",font:{color:"#FFFFFF",bold:true}};
  raw.getRange(`A1:D${rawInputs.length}`).format.autofitColumns();
  const result=allRows.filter(r=>study==="Structural BoM" ? ["Hawkins","Kumar","MKA","Zeitz"].includes(r.case_study) : r.case_study===study);
  const status=wb.worksheets.getOrAdd("Mass Validation");
  status.getUsedRange()?.clear({applyTo:"all"});
  writeTable(status,tableMatrix(result));
  const audit=wb.worksheets.getOrAdd("Mass Formula Audit");
  audit.getUsedRange()?.clear({applyTo:"all"});
  const filtered=formulaRows.filter(r=>r.study===study || (study==="Structural BoM" && ["MKA","Zeitz"].includes(r.study)));
  const a=[Object.keys(filtered[0]),...filtered.map(r=>Object.values(r))];
  writeTable(audit,a);
  const xlsx=await SpreadsheetFile.exportXlsx(wb); await xlsx.save(target);
}

const allRows=csvRows(await fs.readFile(`${outDir}/mass_validation_row_results.csv`,"utf8"));
const formulaRows=csvRows(await fs.readFile(`${outDir}/workbook_formula_audit.csv`,"utf8"));
await exportWorkbook(
  `${prior}/Warneford_Comparison_Regenerated_rowmatched_formulae_FIXED.xlsx`,
  `${outDir}/Warneford_Comparison_Regenerated_rowmatched_formulae_MASS_SALVAGE_V2.xlsx`,
  "Warneford", [],
  [["Raw input","Mass kg","Boundary divisor","Use"],["Selected Warneford component fields","","3","Same-span selected raw output fields only"]],
);
await exportWorkbook(
  `${prior}/UCSB_Comparison_populated_FIXED.xlsx`,
  `${outDir}/UCSB_Comparison_populated_MASS_SALVAGE_V2.xlsx`,
  "UCSB", [
    {sheet:"Sheet1",cell:"D11",formula:"=C11/2"},{sheet:"Sheet1",cell:"D12",formula:"=C12/2"},
  ],
  [["Raw input","Mass kg","Boundary divisor","Use"],["UCSB selected assembly","","2","Direct design and full-project reinforcement are separated in Mass Validation"]],
);
await exportWorkbook(
  `${prior}/Structural_BoM_Validation_Comparison_Format_Final_FIXED.xlsx`,
  `${outDir}/Structural_BoM_Validation_Comparison_Format_Final_MASS_SALVAGE_V2.xlsx`,
  "Structural BoM", [
    {sheet:"MKA_CISC_Comparison",cell:"U48",formula:"='Mass Raw Inputs'!B6/1000/7"},
    {sheet:"MKA_CISC_Comparison",cell:"U50",formula:"='Mass Raw Inputs'!B7/1000/7"},
    {sheet:"Zeitz_Parking_Comparison",cell:"U6",value:null},
    {sheet:"Zeitz_Parking_Comparison",cell:"U10",formula:"=('Mass Raw Inputs'!B2/'Mass Raw Inputs'!C2)*'Mass Raw Inputs'!D2/1000"},
    {sheet:"Zeitz_Parking_Comparison",cell:"U14",formula:"=('Mass Raw Inputs'!B3/'Mass Raw Inputs'!C3)*'Mass Raw Inputs'!D3/1000"},
    {sheet:"Zeitz_Parking_Comparison",cell:"U18",value:null},
  ],
  [["Raw input","Mass kg","Normalization area m2","Reference bay area m2"],["Zeitz cellular steel total",5521907,13300,34.2*17.9],["Zeitz PT total",20383831.883,29100,35.8*18.5],["Zeitz mass-timber total","",19900,36.6*18.3],["MKA Design D column concrete",831575.96041,7,"whole building / floors"],["MKA Design D floor concrete",12664740,7,"whole building / floors"]],
);
