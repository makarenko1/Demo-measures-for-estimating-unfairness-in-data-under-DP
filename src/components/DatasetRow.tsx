/**
 * DatasetRow.tsx - Step 1: the title, the subtitle, and the dataset
 *
 * The first rule of the sheet: EquiPriv, what it measures, and what it is measuring it on,
 * read left to right. Upload CSV changes the data so it is a solid button; Preview only looks
 * at it, so it is outlined.
 *
 * The preview is a rule of its own underneath, opened and closed by that button, so an open
 * preview pushes the sheet down rather than covering any of it.
 */

import { useRef, useState } from 'react';
import type { UploadedDataset } from '../lib/types';

export default function DatasetRow({
  dataset,
  onPickFile,
  parseError,
}: {
  dataset: UploadedDataset | null;
  onPickFile: (f: File) => void;
  parseError: string | null;
}) {
  const [open, setOpen] = useState(false);
  const [drag, setDrag] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  return (
    <>
      <section className="grid top" aria-label="EquiPriv">
        <div className="cell">
          <h1>EquiPriv</h1>
        </div>
        <div className="cell sub">
          <p>
            Estimating
            <br />
            unfairness under
            <br />
            Differential Privacy
          </p>
        </div>
        <div
          className={drag ? 'cell data drag' : 'cell data'}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            const file = e.dataTransfer.files?.[0];
            if (file) onPickFile(file);
          }}
        >
          <h2>Dataset</h2>
          {dataset ? (
            <>
              <div className="file">{dataset.file.name}</div>
              <div className="dims">
                {dataset.rowCount} rows, {dataset.columns.length} columns
              </div>
            </>
          ) : (
            <div className="none">No dataset yet</div>
          )}
          {parseError && <div className="bad">{parseError}</div>}
          <div className="acts">
            <label className="btn" htmlFor="file">
              Upload CSV
            </label>
            <input
              id="file"
              ref={inputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onPickFile(file);
                e.currentTarget.value = '';
              }}
            />
            <button
              className="btn btn-line"
              type="button"
              disabled={!dataset}
              aria-expanded={open && !!dataset}
              aria-controls="preview"
              onClick={() => setOpen((v) => !v)}
            >
              Preview
            </button>
          </div>
        </div>
      </section>

      {dataset && open && (
        <section className="grid preview" id="preview" aria-label="Data preview">
          <div className="cell">
            <div className="wrap">
              <table>
                <thead>
                  <tr>
                    {dataset.columns.map((c) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {dataset.previewRows.map((r, i) => (
                    <tr key={i}>
                      {dataset.columns.map((_, j) => (
                        <td key={j}>{r[j] ?? ''}</td>
                      ))}
                    </tr>
                  ))}
                  {dataset.previewRows.length === 0 && (
                    <tr>
                      <td colSpan={dataset.columns.length || 1}>No data rows found.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </>
  );
}
