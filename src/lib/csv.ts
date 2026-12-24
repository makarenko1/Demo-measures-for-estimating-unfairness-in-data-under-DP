/**
 * lib/csv.ts - Reading and validating an uploaded dataset
 *
 * Unchanged from the previous panel: a minimal quote-aware parser, plus the two checks that
 * keep a file the backend cannot measure from reaching it -- no missing values, and no
 * free-form string columns (categorical strings are fine).
 */

import type { UploadedDataset } from './types';

export function parseCsvLine(line: string): string[] {
  // Minimal CSV parser (handles quotes). Good enough for demo datasets.
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out.map((s) => s.trim());
}

async function readFileText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read file'));
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.readAsText(file);
  });
}

export async function parseCsv(file: File): Promise<UploadedDataset> {
  const text = await readFileText(file);
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (!lines.length) return { file, columns: [], rowCount: 0, previewRows: [] };

  const columns = parseCsvLine(lines[0]);
  const rows = lines.slice(1).map(parseCsvLine);

  // Validate: reject NaNs / missing values and reject non-categorical string columns.
  // (Categorical strings are allowed; free-form strings are not.)
  const maxScan = Math.min(rows.length, 2000);
  const uniques: Array<Set<string>> = columns.map(() => new Set());
  const stringCounts: number[] = columns.map(() => 0);

  const uniqueThreshold = Math.min(50, Math.max(10, Math.floor(rows.length * 0.2)));

  for (let i = 0; i < maxScan; i++) {
    const r = rows[i] ?? [];
    for (let j = 0; j < columns.length; j++) {
      const raw = (r[j] ?? '').trim();

      // NaN / missing check
      if (raw.length === 0 || /^nan$/i.test(raw)) {
        throw new Error(`Invalid value detected: NaN/missing in column "${columns[j]}" (row ${i + 2}).`);
      }

      // string vs numeric check
      const num = Number(raw);
      const isNumeric = Number.isFinite(num) && raw !== '';
      if (!isNumeric) {
        stringCounts[j] += 1;
        if (uniques[j].size <= uniqueThreshold + 1) uniques[j].add(raw);
      }
    }
  }

  for (let j = 0; j < columns.length; j++) {
    if (stringCounts[j] === 0) continue; // numeric column
    // If there are too many unique string values, treat as free-form strings and reject.
    if (uniques[j].size > uniqueThreshold) {
      throw new Error(
        `String data detected in column "${columns[j]}" that does not look categorical (too many unique values). ` +
          `Please encode it as categorical or numeric before uploading.`
      );
    }
  }

  return { file, columns, rowCount: rows.length, previewRows: rows.slice(0, 5) };
}
