export const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';

async function postJson(path: string, payload: unknown) {
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const msg = await res.text();
      alert(msg || 'Backend error');
      window.location.reload();
      throw new Error(msg || 'Backend error');
    }

    return res.json();
  } catch (e: any) {
    // This typically means the backend isn't reachable or CORS blocked the request.
    alert(
      'Failed to fetch from backend.\n\n' +
        'Make sure the backend is running on http://localhost:8000 and that you started it with:\n' +
        '  uvicorn backend.app.main:app --reload --port 8000\n\n' +
        'Then reload this page.'
    );
    window.location.reload();
    throw e;
  }
}

export function apiRun(payload: unknown) {
  return postJson('/run', payload);
}

export function apiExplain(payload: unknown) {
  return postJson('/explain', payload);
}
