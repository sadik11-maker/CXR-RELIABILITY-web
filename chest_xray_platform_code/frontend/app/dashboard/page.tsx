import { getHealth, getMetrics, getModels } from "@/lib/api";

export default async function Dashboard() {
  let health:any = null, models:any = null, metrics:any = null, error = "";
  try { [health, models, metrics] = await Promise.all([getHealth(), getModels(), getMetrics()]); }
  catch (e) { error = e instanceof Error ? e.message : "API unavailable"; }
  return <div className="content">
    <div className="eyebrow">Workspace / Dashboard</div><h1>Research dashboard</h1>
    <p className="muted">A live overview of the API connection and configured model artifacts.</p>
    <div className="grid">
      <section className="card span-4"><div className="muted">Backend status</div><div className="stat">{health?.status || "Unknown"}</div><span className="pill">{health?.inference_ready ? "Inference ready" : "Inference not enabled"}</span></section>
      <section className="card span-4"><div className="muted">Registered models</div><div className="stat">{models?.models?.length ?? "—"}</div><p className="muted">Model registry entries</p></section>
      <section className="card span-4"><div className="muted">Research metrics</div><div className="stat">{metrics?.models?.length ?? "—"}</div><p className="muted">Verified metric records loaded</p></section>
      <section className="card span-12"><h2>Model registry</h2>
        {error && <p className="warning">{error}. Start the FastAPI backend and refresh.</p>}
        <div style={{display:"grid",gap:10}}>
          {(models?.models || []).map((m:any)=><div key={m.id} style={{display:"flex",justifyContent:"space-between",gap:12,borderBottom:"1px solid #203149",padding:"10px 0"}}><span>{m.name}</span><span className="muted">{m.checkpoint_found ? "Checkpoint found" : "Checkpoint not found"}</span></div>)}
        </div>
        <p className="muted" style={{fontSize:12,marginTop:12}}>{health?.message || "Connect the backend to load current status."}</p>
      </section>
    </div>
  </div>;
}
