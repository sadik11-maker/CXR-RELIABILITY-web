"use client";
import { useState } from "react";
import { submitPrediction } from "@/lib/api";

const models = [
  ["convnext_tiny","ConvNeXt-Tiny"],["efficientnet_b0","EfficientNet-B0"],
  ["resnet50","ResNet50"],["densenet121","DenseNet121"],
  ["hybrid_a","Hybrid A"],["hybrid_c","Hybrid C"],["hybrid_d","Hybrid D"]
];

export default function Analyze() {
  const [file,setFile] = useState<File|null>(null);
  const [model,setModel] = useState("convnext_tiny");
  const [busy,setBusy] = useState(false);
  const [result,setResult] = useState<any>(null);
  const [error,setError] = useState("");
  async function run() {
    if(!file) return;
    setBusy(true); setError(""); setResult(null);
    try { setResult(await submitPrediction(model,file)); }
    catch(e) { setError(e instanceof Error ? e.message : "Request failed"); }
    finally { setBusy(false); }
  }
  return <div className="content">
    <div className="eyebrow">Workspace / Analysis</div><h1>X-ray analysis</h1>
    <p className="muted">Upload an image and select a research model. Real inference becomes available after the notebook model pipeline is connected.</p>
    <div className="grid">
      <section className="card span-8">
        <h2>Upload chest X-ray</h2>
        <label className="drop" style={{display:"block",cursor:"pointer"}}>
          <input type="file" accept="image/*,.dcm" onChange={e=>{setFile(e.target.files?.[0]||null);setResult(null);}} style={{display:"none"}}/>
          <div style={{fontSize:28}}>＋</div><strong>{file ? file.name : "Choose an image or DICOM file"}</strong>
          <p className="muted">Maximum 20 MB · Image preview will appear after selection</p>
        </label>
        {file && file.type.startsWith("image/") && <img alt="Selected X-ray preview" src={URL.createObjectURL(file)} style={{maxHeight:300,maxWidth:"100%",objectFit:"contain",marginTop:16,borderRadius:10}}/>}
        <label style={{display:"block",marginTop:20}}>Model<select className="field" value={model} onChange={e=>setModel(e.target.value)}>{models.map(([id,name])=><option value={id} key={id}>{name}</option>)}</select></label>
        <button className="btn" style={{marginTop:18}} disabled={!file||busy} onClick={run}>{busy?"Submitting…":"Run analysis"}</button>
        {error && <p className="warning" style={{marginTop:16}}>{error}</p>}
        {result && <div className="card" style={{marginTop:18}}><h2>Model output</h2>{result.findings.map((x:any)=><div key={x.finding} style={{display:"flex",justifyContent:"space-between",padding:"8px 0",borderBottom:"1px solid #203149"}}><span>{x.finding}</span><strong>{(x.probability*100).toFixed(1)}%</strong></div>)}<p className="muted">{result.warning}</p></div>}
      </section>
      <section className="card span-4"><h2>Before you begin</h2><p className="muted">The backend must have the correct trained checkpoint, model architecture and preprocessing pipeline connected.</p><div className="warning">This is an experimental research tool, not a medical device. Do not use its output for diagnosis, treatment or clinical decisions.</div></section>
    </div>
  </div>;
}
