import Link from "next/link";
import { ArrowRight, ChartNoAxesCombined, ScanEye, ShieldCheck } from "lucide-react";

const features = [
  { index: "01 / PERFORMANCE", title: "Compare model behavior", text: "Review measured validation and test performance across the audited CNNs.", icon: ChartNoAxesCombined },
  { index: "02 / EXPLANATIONS", title: "Inspect model attention", text: "Explore Grad-CAM overlays and localization results from the reliability audit.", icon: ScanEye },
  { index: "03 / RELIABILITY", title: "Look beyond one score", text: "Examine calibration, shortcut sensitivity, and known dataset limitations.", icon: ShieldCheck },
];

export default function Home() {
  return (
    <div className="content home">
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">Chest X-ray · Model reliability research</div>
          <h1>Measure what<br /><span>accuracy misses.</span></h1>
          <p className="muted">An interactive research workspace for studying performance, calibration, explainability, and shortcut behavior in chest X-ray classification models.</p>
          <div className="hero-actions">
            <Link className="btn" href="/dashboard">Explore the audit <ArrowRight size={16} aria-hidden="true" /></Link>
            <Link className="btn-secondary" href="/analyze">Open X-ray analysis</Link>
          </div>
        </div>
        <div className="hero-visual" aria-hidden="true">
          <div className="orbit">
            <span className="orbit-tag one">PERFORMANCE</span>
            <span className="orbit-tag two">CALIBRATION</span>
            <span className="orbit-tag three">EXPLAINABILITY</span>
            <div className="orbit-core">CXR / AI</div>
          </div>
        </div>
      </section>

      <div className="home-stats" aria-label="Study scope">
        <div className="home-stat"><strong>14</strong><span>NIH findings</span></div>
        <div className="home-stat"><strong>4</strong><span>Audited CNN models</span></div>
        <div className="home-stat"><strong>3</strong><span>Training seeds</span></div>
      </div>

      <div className="grid home-features">
        {features.map(({ index, title, text, icon: Icon }) => (
          <section className="card span-4 feature-card" key={index}>
            <span className="feature-index">{index}</span>
            <h2><Icon size={17} aria-hidden="true" style={{ color: "var(--mint)", verticalAlign: "-3px", marginRight: 8 }} />{title}</h2>
            <p className="muted">{text}</p>
          </section>
        ))}
        <section className="warning span-12 prototype-note">
          <div><strong>Research prototype only.</strong> This is not a medical device. Do not use model outputs for diagnosis or clinical decisions.</div>
        </section>
      </div>
    </div>
  );
}
