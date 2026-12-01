const BASE = import.meta.env.VITE_API_URL || "/api";

async function get(path, params) {
  const qs = new URLSearchParams(Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)])));
  let res;
  try {
    res = await fetch(`${BASE}${path}?${qs}`);
  } catch {
    throw new Error("Cannot reach the prediction server. Is the backend running (make run-backend)?");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    const msg = Array.isArray(d) ? d.map((e) => e.msg).join("; ") : d;
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return body;
}

export const fetchPrediction = ({ ticker, model, days, years }) => get("/predict", { ticker, model, days, years });

export const fetchContext = (ticker) => get("/context", { ticker });

export const fetchImprovement = () => get("/improvement", { history: 20 });

export const searchSymbols = (q) => get("/search", { q });

async function send(method, path, body) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error("Cannot reach the prediction server. Is the backend running (make run-backend)?");
  }
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error((Array.isArray(d) ? d.map((e) => e.msg).join("; ") : d) || `Request failed (${res.status})`);
  }
  return data;
}

export const fetchWatchlist = () => get("/watchlist", {});
export const addToWatchlist = (symbol, name = "") => send("POST", "/watchlist", { symbol, name });
export const removeFromWatchlist = (symbol) => send("DELETE", `/watchlist/${encodeURIComponent(symbol)}`);
export const fetchWatchForecast = (symbol, days = 30, model = "factor_lstm") =>
  get(`/watchlist/${encodeURIComponent(symbol)}/forecast`, { days, model });

export const fetchTrack = (symbol, model = "factor_lstm") => get(`/track/${encodeURIComponent(symbol)}`, { model });
