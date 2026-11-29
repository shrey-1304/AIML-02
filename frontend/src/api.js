const BASE = import.meta.env.VITE_API_BASE ?? "";

async function req(path, opts = {}) {
  const r = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!r.ok) {
    const text = await r.text();
    throw new Error(`${r.status} ${text}`);
  }
  return r.json();
}

export const api = {
  health: () => req("/api/health"),
  list: (status) => req(`/api/predictions${status ? `?status=${status}` : ""}`),
  get: (id) => req(`/api/predictions/${id}`),
  review: (id, body) => req(`/api/predictions/${id}/review`, { method: "POST", body: JSON.stringify(body) }),
  audit: () => req("/api/audit?limit=100"),
  poll: () => req("/api/poll", { method: "POST" }),
  url: (path) => `${BASE}${path}`,
};
