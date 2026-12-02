const API = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";

export async function getHealth() {
  const response = await fetch(`${API}/api/health`, { cache: "no-store" });
  if (!response.ok) throw new Error("Backend health check failed");
  return response.json();
}
export async function getModels() {
  const response = await fetch(`${API}/api/models`, { cache: "no-store" });
  if (!response.ok) throw new Error("Could not load models");
  return response.json();
}
export async function getMetrics() {
  const response = await fetch(`${API}/api/metrics`, { cache: "no-store" });
  if (!response.ok) throw new Error("Could not load metrics");
  return response.json();
}
export async function getCalibration() {
  const response = await fetch(`${API}/api/calibration`, { cache: "no-store" });
  if (!response.ok) throw new Error("Could not load calibration results");
  return response.json();
}
export async function submitPrediction(model: string, file: File) {
  const body = new FormData();
  body.append("model", model);
  body.append("file", file);
  const response = await fetch(`${API}/api/predict`, { method: "POST", body });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "Prediction failed");
  return payload;
}

export async function submitExplain(model: string, finding: string, file: File) {
  const body = new FormData();
  body.append("model", model);
  body.append("finding", finding);
  body.append("file", file);
  const response = await fetch(`${API}/api/explain`, { method: "POST", body });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "Grad-CAM request failed");
  return payload;
}
