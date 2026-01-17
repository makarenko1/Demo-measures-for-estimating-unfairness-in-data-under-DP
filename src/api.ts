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
  return postJson('/api/run', payload);
}

/**
 * Calls /api/explain endpoint to generate explanation for a histogram bar
 * 
 * Request payload should contain:
 * - title: Histogram title (required)
 * - labels: Array of category labels (required)
 * - values: Array of bar values (required)
 * - truth_values: Optional array of ground truth values (for admin mode)
 * - unfair_tuples: Optional array of problematic data records (for ChatGPT analysis)
 * - openai_api_key: Optional OpenAI API key (enables ChatGPT-powered explanations)
 * - criterion_description: Optional human-readable description of fairness criterion
 * 
 * When unfair_tuples and openai_api_key are provided, explanation is generated
 * by analyzing patterns in the problematic tuples using ChatGPT.
 * 
 * @param payload - Explanation request with optional ChatGPT parameters
 * @returns Object with 'explanation' string property
 */
export function apiExplain(payload: unknown) {
  return postJson('/api/explain', payload);
}
