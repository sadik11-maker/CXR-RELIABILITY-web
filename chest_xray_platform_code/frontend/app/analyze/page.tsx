"use client";
import { useEffect, useState } from "react";
import { submitExplain, submitPrediction } from "@/lib/api";

const models = [
  ["convnext_tiny","ConvNeXt-Tiny"],["efficientnet_b0","EfficientNet-B0"],
  ["resnet50","ResNet50"],["densenet121","DenseNet121"],
  ["ensemble","Ensemble (mean of four calibrated models)"]
];

export default function Analyze() {
  const [file,setFile] = useState<File|null>(null);
  const [model,setModel] = useState("convnext_tiny");
  const [busy,setBusy] = useState(false);
  const [camBusy,setCamBusy] = useState(false);
  const [result,setResult] = useState<any>(null);
  const [cam,setCam] = useState<any>(null);
  const [finding,setFinding] = useState("");
  const [error,setError] = useState("");
  const [preview,setPreview] = useState("");
  useEffect(() => { if (!file || !file.type.startsWith("image/")) { setPreview(""); return; } const url=URL.createObjectURL(file); setPreview(url); return () => URL.revokeObjectURL(url); },[file]);
  async function run() {
    if(!file) return;
    setBusy(true); setError(""); setResult(null);
    try { const value=await submitPrediction(model,file); setResult(value); setFinding(value.findings.slice().sort((a:any,b:any)=>b.probability-a.probability)[0]?.finding||""); }
    catch(e) { setError(e instanceof Error ? e.message : "Request failed"); }
    finally { setBusy(false); }
  }
  async function runCam() {
    if(!file||!finding) return;
    setCamBusy(true); setError("");
    try { setCam(await submitExplain(model,finding,file)); }
    catch(e) { setError(e instanceof Error ? e.message : "Grad-CAM failed"); }
    finally { setCamBusy(false); }
  }
  return <div className="content">
    <div className="eyebrow">Workspace / Analysis</div><h1>X-ray analysis</h1>
    <p className="muted">Upload a PNG or JPEG and select one of the trained seed-0 models, or their calibrated probability ensemble.</p>
    <div className="grid">
      <section className="card span-8">
        <h2>Upload chest X-ray</h2>
        <label className="drop" style={{display:"block",cursor:"pointer"}}>
          <input type="file" accept="image/png,image/jpeg" onChange={e=>{setFile(e.target.files?.[0]||null);setResult(null);setCam(null);}} style={{display:"none"}}/>
          <div style={{fontSize:28}}>＋</div><strong>{file ? file.name : "Choose an image or DICOM file"}</strong>
          <p className="muted">Maximum 20 MB · Image preview will appear after selection</p>
        </label>
        {preview && <img alt="Selected X-ray preview" src={preview} style={{maxHeight:300,maxWidth:"100%",objectFit:"contain",marginTop:16,borderRadius:10}}/>}
        <label style={{display:"block",marginTop:20}}>Model<select className="field" value={model} onChange={e=>{setModel(e.target.value);setResult(null);setCam(null);}}>{models.map(([id,name])=><option value={id} key={id}>{name}</option>)}</select></label>
        <button className="btn" style={{marginTop:18}} disabled={!file||busy} onClick={run}>{busy?"Submitting…":"Run analysis"}</button>
        {error && <p className="warning" style={{marginTop:16}}>{error}</p>}
        {result && <div className="card" style={{marginTop:18}}><h2>Calibrated model output</h2>{result.findings.map((x:any)=><div key={x.finding} style={{display:"flex",justifyContent:"space-between",padding:"8px 0",borderBottom:"1px solid #203149"}}><span>{x.finding}</span><strong>{(x.probability*100).toFixed(1)}%</strong></div>)}<p className="muted">{result.warning}</p>
          <h2 style={{marginTop:20}}>Grad-CAM attribution</h2><label>Finding<select className="field" value={finding} onChange={e=>{setFinding(e.target.value);setCam(null);}}>{result.findings.map((x:any)=><option value={x.finding} key={x.finding}>{x.finding}</option>)}</select></label>
          <button className="btn" style={{marginTop:12}} disabled={camBusy||!finding} onClick={runCam}>{camBusy?"Generating…":"Generate Grad-CAM"}</button>
          {cam && <><img alt={`Grad-CAM overlay for ${cam.finding}`} src={`data:image/png;base64,${cam.overlay_png_base64}`} style={{display:"block",maxWidth:"100%",maxHeight:512,objectFit:"contain",marginTop:16,borderRadius:10}}/><p className="muted">{cam.warning}</p></>}
        </div>}
      </section>
      <section className="card span-4"><h2>Before you begin</h2><p className="muted">The backend must have the correct trained checkpoint, model architecture and preprocessing pipeline connected.</p><div className="warning">This is an experimental research tool, not a medical device. Do not use its output for diagnosis, treatment or clinical decisions.</div></section>
    </div>
  </div>;
}
