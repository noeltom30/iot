// The same prediction records as the legacy summary, with new confidence and
// clinician fields retained. Missing values are empty cells, not string nulls.
export function predictionsCsv(rows: object[]): string {
  if (!rows.length) return '';
  const columns = [...new Set(rows.flatMap(row => Object.keys(row)))];
  const cell = (value: unknown) => {
    const text = value == null ? '' : String(value);
    return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  return [columns.map(cell).join(','), ...rows.map(row => columns.map(key => cell((row as Record<string, unknown>)[key])).join(','))].join('\r\n') + '\r\n';
}

export function downloadFile(content: string, filename: string, mime: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const link = document.createElement('a');
  link.href = url; link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
