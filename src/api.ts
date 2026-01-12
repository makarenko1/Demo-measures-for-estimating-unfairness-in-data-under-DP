export const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';

async function postJson(path: string, payload: unknown) {
  const url = `${API_BASE}${path}`;

  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  } catch (e: any) {
    // Backend unreachable / CORS / network error
    throw new Error(
      `Failed to reach backend at ${url}. ` +
      `Make sure it's running: uvicorn backend.main:app --reload --reload-dir backend --port 8000`
    );
  }

  if (!res.ok) {
    const msg = await res.text().catch(() => '');
    throw new Error(msg || `Backend error ${res.status} ${res.statusText}`);
  }

  return res.json();
}

export function apiRun(payload: unknown) {
  return postJson('/api/run', payload);
}

export function apiExplain(payload: unknown) {
  return postJson('/api/explain', payload);
}
