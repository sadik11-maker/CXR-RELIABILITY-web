import Link from "next/link";

export default function Home() {
  return <div className="content">
    <div className="eyebrow">Machine learning · Deep learning · Reliability</div>
    <h1>Beyond accuracy.<br/><span style={{color:"#45d6b5"}}>Measure reliability.</span></h1>
    <p className="muted" style={{maxWidth:720}}>A research platform for auditing chest X-ray classification models through performance, calibration, explainability and shortcut analysis.</p>
    <div className="grid">
      <section className="card span-8">
        <div className="eyebrow">Project workspace</div><h2 style={{marginTop:10}}>Explore the reliability audit</h2>
        <p className="muted">Review model performance, inspect explainability methods and explore the experimental findings from your NIH ChestX-ray14 research.</p>
        <Link className="btn" href="/dashboard" style={{display:"inline-block",marginTop:12}}>Open dashboard →</Link>
      </section>
      <section className="card span-4"><div className="eyebrow">Dataset</div><div className="stat">ChestX-ray14</div><p className="muted">14 finding labels · Multi-label classification</p></section>
      <section className="card span-6"><h2>Model analysis</h2><p className="muted">EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny and CNN–Transformer hybrid experiments.</p></section>
      <section className="card span-6"><h2>Reliability analysis</h2><p className="muted">Calibration, CAM localization, shortcut sensitivity and distribution-shift analysis.</p></section>
      <section className="span-12 warning">Research prototype only. Predictions and visual explanations are not medical advice and must not be used for diagnosis or treatment decisions.</section>
    </div>
  </div>;
}
