import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const edits = [
  ["Warneford_authoritative_before.xlsx", "Warneford_authoritative_corrected.xlsx", "6.6x6.6", "AN40", '=IF(OR(C40="",T40=""),"",C40-T40-T42)'],
  ["UCSB_authoritative_before.xlsx", "UCSB_authoritative_corrected.xlsx", "Sheet1", "D11", "=C11/2"],
  ["UCSB_authoritative_before.xlsx", "UCSB_authoritative_corrected.xlsx", "Sheet1", "D12", "=C12/2"],
];
const loaded = new Map();
for (const [input, output, sheet, cell, formula] of edits) {
  if (!loaded.has(input)) loaded.set(input, await SpreadsheetFile.importXlsx(await FileBlob.load(input)));
  const wb = loaded.get(input);
  wb.worksheets.getItem(sheet).getRange(cell).formulas = [[formula]];
  const check = await wb.inspect({kind: "table", range: `${sheet}!${cell}`, include: "values,formulas", tableMaxRows: 1, tableMaxCols: 1});
  console.log(`${input} ${sheet}!${cell}: ${check.ndjson}`);
}
// These existing displayed percentage formulas are re-seeded unchanged because the
// import preserves their cached values but does not expose their formula text.
const warneford = loaded.get("Warneford_authoritative_before.xlsx").worksheets.getItem("6.6x6.6");
warneford.getRange("AO39").formulas = [["=IFERROR(AN39/C39,\"\")"]];
warneford.getRange("AO40").formulas = [["=IFERROR(AN40/C40,\"\")"]];
for (const [input, wb] of loaded) {
  const output = input.startsWith("Warneford") ? "Warneford_authoritative_corrected.xlsx" : "UCSB_authoritative_corrected.xlsx";
  await (await SpreadsheetFile.exportXlsx(wb)).save(output);
}
