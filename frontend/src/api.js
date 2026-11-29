// Small wrapper around the FastAPI backend. In development Vite proxies /api to :8000;
// in production FastAPI serves this app, so relative URLs work in both.
const BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, options);
  } catch {
    throw new ApiError("Couldn't reach the server. Check your connection and try again.", 0);
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    const message = typeof detail === "string" ? detail : "Something went wrong. Please try again.";
    throw new ApiError(message, res.status);
  }
  return body;
}

export function analyzeImage(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/analyze", { method: "POST", body: form });
}

export function askQuestion({ question, food, grams, analysisId }) {
  return request("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, food, grams, analysis_id: analysisId ?? null }),
  });
}

export function getFood(name) {
  return request(`/api/foods/${encodeURIComponent(name)}`);
}

export function searchFoods(q, limit = 8) {
  return request(`/api/foods?${new URLSearchParams({ q, limit })}`);
}

export function getHistory(limit = 8) {
  return request(`/api/history?limit=${limit}`);
}
