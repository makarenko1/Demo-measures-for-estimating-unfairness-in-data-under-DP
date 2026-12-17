/**
 * api.ts - API Client Functions
 * 
 * Handles all communication with the FastAPI backend.
 * Provides wrappers for /api/run and /api/explain endpoints.
 * 
 * The backend runs on http://localhost:8000 by default.
 * Can be configured via VITE_API_BASE environment variable.
 */

// Backend API base URL (can be overridden via VITE_API_BASE environment variable)
export const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';

/**
 * Generic POST request handler for JSON endpoints
 * Handles errors gracefully with informative messages
 * 
 * @param path - API endpoint path (e.g., '/api/run')
 * @param payload - Request body (will be JSON stringified)
 * @returns Parsed response JSON
 * @throws Error with helpful message if request fails
 */
/**
 * Turns a FastAPI error body into something worth showing a user.
 *
 * An HTTPException serialises as {"detail": "..."}; surfacing the raw body put
 * the JSON braces straight into the explanation dialog and the readability-pass
 * error line. Falls back to the body as-is when it is not that shape.
 */
async function errorText(res: Response): Promise<string> {
  const body = await res.text().catch(() => '');
  if (body) {
    try {
      const parsed = JSON.parse(body);
      const detail = parsed?.detail;
      if (typeof detail === 'string' && detail.trim()) return detail;
      if (Array.isArray(detail)) {
        // Pydantic validation errors arrive as a list of {loc, msg, ...}.
        const msgs = detail.map((d: any) => d?.msg).filter((m: any) => typeof m === 'string');
        if (msgs.length) return msgs.join('; ');
      }
    } catch {
      // Not JSON -- fall through and use the body verbatim.
    }
  }
  return body || `Backend error ${res.status} ${res.statusText}`;
}

async function postJson(path: string, payload: unknown, signal?: AbortSignal) {
  const url = `${API_BASE}${path}`;

  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (e: any) {
    // Propagate user-initiated aborts so callers can distinguish them from real errors.
    if (signal?.aborted || e?.name === 'AbortError') throw e;
    // Backend unreachable / CORS / network error
    throw new Error(
      `Failed to reach backend at ${url}. ` +
      `Make sure it's running: uvicorn backend.main:app --reload --reload-dir backend --port 8000`
    );
  }

  if (!res.ok) {
    throw new Error(await errorText(res));
  }

  return res.json();
}

/**
 * Calls /api/run endpoint to calculate measures and/or verify models
 * 
 * Request payload should contain:
 * - csv_text: CSV data as string
 * - criteria1, criteria2: Fairness criteria arrays
 * - measures: Array of measure configurations (key, epsilon, etc.)
 * - models: Array of model names to verify
 * - compare_to_truth: Boolean for admin mode
 * 
 * @param payload - Run configuration request
 * @returns Results object with measures and models arrays
 */
export function apiRun(payload: unknown) {
  // /api/run responds as newline-delimited JSON (NDJSON) even for models-only runs.
  // Using res.json() will fail with: "Unexpected non-whitespace character after JSON".
  // For non-stream usage, we fetch the full text and parse the *last* JSON object.
  return (async () => {
    const url = `${API_BASE}/api/run`;
    let res: Response;
    try {
      res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
    } catch (e: any) {
      throw new Error(
        `Failed to reach backend at ${url}. ` +
          `Make sure it's running: uvicorn backend.main:app --reload --reload-dir backend --port 8000`
      );
    }

    if (!res.ok) {
      const msg = await res.text().catch(() => '');
      throw new Error(msg || `Backend error ${res.status} ${res.statusText}`);
    }

    const text = await res.text();

    // /api/run returns NDJSON (one JSON object per line). In some environments
    // it's possible to receive partial/extra lines; be tolerant and pick the
    // last *successfully parsed* JSON object.
    const rawLines = text.split('\n');
    let lastObj: any = null;
    let sawAnyLine = false;

    for (const raw of rawLines) {
      const line = raw.trim();
      if (!line) continue;
      sawAnyLine = true;
      try {
        const obj: any = JSON.parse(line);
        // Backend may encode failures inside an "error" field while still returning HTTP 200.
        if (obj && typeof obj.error === 'string' && obj.error.trim().length > 0) {
          const err: any = new Error(obj.error);
          // Mark so we don't accidentally swallow it in the catch below.
          err.__ndjsonBackendError = true;
          throw err;
        }
        lastObj = obj;
      } catch (e: any) {
        // If the backend explicitly signaled an error, surface it.
        if (e?.__ndjsonBackendError) throw e;

        // Otherwise, ignore parse errors for intermediate/partial lines; we'll fall back below
        // if nothing parsed.
      }
    }

    if (lastObj !== null) return lastObj;
    if (!sawAnyLine) throw new Error('Empty response from backend');

    // Fallback: maybe the backend returned a single JSON object (not NDJSON).
    try {
      const obj: any = JSON.parse(text.trim());
      if (obj && typeof obj.error === 'string' && obj.error.trim().length > 0) {
        throw new Error(obj.error);
      }
      return obj;
    } catch (e: any) {
      // Surface a helpful message that includes a small preview.
      const preview = text.trim().slice(0, 400);
      throw new Error(
        `Failed to parse backend response. First 400 chars:\n${preview}\n\nOriginal error: ${e?.message ?? e}`
      );
    }
  })();
}

/**
 * Streams results from /api/run as they become available
 * 
 * The backend streams newline-delimited JSON objects. Each line contains
 * a partial Results object with measures completed so far. The onUpdate
 * callback is invoked for each line received.
 * 
 * @param payload - Run configuration request
 * @param onUpdate - Callback invoked with each partial Results update
 * @param signal - AbortSignal to stop streaming (optional)
 * @returns Promise that resolves when stream completes
 */
export async function apiRunStreaming(
  payload: unknown,
  onUpdate: (results: unknown) => void,
  signal?: AbortSignal
): Promise<void> {
  const url = `${API_BASE}/api/run`;

  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (e: any) {
    // If the user pressed Stop, fetch may reject with AbortError (browser)
    // or other abort-related errors. This should be treated as a normal stop.
    if (signal?.aborted || e?.name === 'AbortError') {
      return;
    }
    throw new Error(
      `Failed to reach backend at ${url}. ` +
      `Make sure it's running: uvicorn backend.main:app --reload --reload-dir backend --port 8000`
    );
  }

  if (!res.ok) {
    const msg = await res.text().catch(() => '');
    throw new Error(msg || `Backend error ${res.status} ${res.statusText}`);
  }

  // Read streaming response line by line
  const reader = res.body?.getReader();
  if (!reader) {
    throw new Error('No response body');
  }

  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      let chunk;
      try {
        chunk = await reader.read();
      } catch (e: any) {
        // When the user aborts, some runtimes throw here (e.g. "BodyStreamBuffer was aborted")
        // instead of at fetch(). Treat this as a normal stop with no error.
        if (signal?.aborted || e?.name === 'AbortError') {
          break;
        }
        // Also handle common abort message variants.
        if (typeof e?.message === 'string' && e.message.toLowerCase().includes('aborted')) {
          break;
        }
        throw e;
      }

      const { done, value } = chunk;
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      
      // Process all complete lines
      for (let i = 0; i < lines.length - 1; i++) {
        const line = lines[i].trim();
        if (line) {
          try {
            const data: any = JSON.parse(line);
            if (data && typeof data.error === 'string' && data.error.trim().length > 0) {
              throw new Error(data.error);
            }
            onUpdate(data);
          } catch (e: any) {
            // If the backend signaled an error (we throw above), bubble it up to the caller.
            if (e instanceof Error) {
              throw e;
            }
            console.error('Failed to parse streaming response:', line, e);
          }
        }
      }
      
      // Keep the incomplete last line in the buffer
      buffer = lines[lines.length - 1];
    }

    // Process any remaining data in buffer
    if (buffer.trim()) {
      try {
        const data: any = JSON.parse(buffer);
        if (data && typeof data.error === 'string' && data.error.trim().length > 0) {
          throw new Error(data.error);
        }
        onUpdate(data);
      } catch (e: any) {
        if (e instanceof Error) {
          throw e;
        }
        console.error('Failed to parse final streaming response:', buffer, e);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

/**
 * Streams a DPXPlain explanation from /api/explain.
 *
 * The backend emits newline-delimited JSON: `{progress:{done,total}}` objects
 * while Phase 3 scores the candidate predicates (two measure evaluations each,
 * which is slow for Repair-MaxSAT), then one `{result:...}` object carrying the
 * explanation table. `onProgress` is called for each progress line.
 *
 * @returns the final explanation result object
 */
export async function apiExplainStreaming(
  payload: unknown,
  onProgress?: (done: number, total: number) => void,
  signal?: AbortSignal
): Promise<any> {
  const url = `${API_BASE}/api/explain`;

  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (e: any) {
    if (signal?.aborted || e?.name === 'AbortError') throw e;
    throw new Error(
      `Failed to reach backend at ${url}. ` +
        `Make sure it's running: uvicorn backend.main:app --reload --reload-dir backend --port 8000`
    );
  }

  if (!res.ok) {
    throw new Error(await errorText(res));
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error('No response body');

  const decoder = new TextDecoder();
  let buffer = '';
  let result: any = null;

  const handle = (line: string) => {
    if (!line.trim()) return;
    const obj: any = JSON.parse(line);
    if (typeof obj?.error === 'string' && obj.error.trim()) throw new Error(obj.error);
    if (obj?.progress && onProgress) onProgress(obj.progress.done, obj.progress.total);
    if (obj?.result) result = obj.result;
  };

  try {
    while (true) {
      let chunk;
      try {
        chunk = await reader.read();
      } catch (e: any) {
        if (signal?.aborted || e?.name === 'AbortError') break;
        throw e;
      }
      const { done, value } = chunk;
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      for (let i = 0; i < lines.length - 1; i++) handle(lines[i]);
      buffer = lines[lines.length - 1];
    }
    if (buffer.trim()) handle(buffer);
  } finally {
    reader.releaseLock();
  }

  // A user-initiated close aborts the stream mid-flight; that is not a failure,
  // and reporting it as one raced the modal's own "cancelled" message.
  if (!result) {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    throw new Error('Explanation ended without producing a result.');
  }
  return result;
}

/**
 * Asks /api/explain/text for the paragraph shown above a DPXPlain explanation.
 *
 * Called for every explanation, not on request: the paragraph is the explanation
 * the reader sees, and the table is its supporting detail. The report sent here
 * is already a differentially private release, so this is post-processing: it
 * spends no privacy budget and discloses no record.
 */
export function apiWriteExplanation(report: string, signal?: AbortSignal) {
  return postJson('/api/explain/text', { report }, signal) as Promise<{ explanation: string }>;
}

/**
 * Calls /api/query to run aggregate queries with differential privacy.
 *
 * Request payload should contain:
 * - csv_text: CSV data as string
 * - dataset_filename: Original filename (optional)
 * - queries: Array of { criterion: {a,b,c}, agg: 'average'|'median', epsilon: number }
 * - compare_to_truth: Boolean for admin mode (include non-private results)
 *
 * @param payload - Aggregate query request
 * @returns Object with a `results` array, one entry per query
 */
export function apiQuery(payload: unknown, signal?: AbortSignal) {
  return postJson('/api/query', payload, signal);
}
