import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

for (const [file, sheet, range] of [
  ["Warneford_authoritative_before.xlsx", "6.6x6.6", "AN39:AO42"],
  ["UCSB_authoritative_before.xlsx", "Sheet1", "C10:AP12"],
]) {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(file));
  const ws = workbook.worksheets.getItem(sheet);
  console.log(`${file} formulas:`, ws.getRange(range).formulas);
  const data = await workbook.inspect({kind: "table", range: `${sheet}!${range}`, include: "values,formulas", tableMaxRows: 10, tableMaxCols: 45});
  console.log(`--- ${file} ${sheet}!${range} ---\n${data.ndjson}`);
}
