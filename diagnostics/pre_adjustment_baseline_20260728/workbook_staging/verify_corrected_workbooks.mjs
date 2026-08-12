import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";
for (const [file, sheet, range] of [
  ["Warneford_authoritative_corrected.xlsx", "6.6x6.6", "AN39:AO42"],
  ["UCSB_authoritative_corrected.xlsx", "Sheet1", "C11:D12"],
]) {
  const wb = await SpreadsheetFile.importXlsx(await FileBlob.load(file));
  const ws = wb.worksheets.getItem(sheet);
  console.log(file, ws.getRange(range).formulas, ws.getRange(range).values);
}
