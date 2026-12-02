import type { Metadata } from "next";
import "./globals.css";
import Link from "next/link";

export const metadata: Metadata = {
  title: "CXR Reliability Audit",
  description: "Research platform for chest X-ray model reliability analysis",
};

const links = [
  ["Overview", "/"],
  ["Dashboard", "/dashboard"],
  ["X-ray Analysis", "/analyze"],
  ["Model Comparison", "/compare"],
  ["Explainability", "/explainability"],
  ["Calibration", "/calibration"],
  ["Shortcut Audit", "/shortcuts"],
  ["Research Results", "/research"],
  ["About Project", "/about"],
];

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <div className="shell">
          <aside className="sidebar">
            <div className="brand">CXR <span>RELIABILITY</span></div>
            <div className="navlabel">Research workspace</div>
            <nav className="nav">
              {links.map(([label, href]) => <Link key={href} href={href}>{label}</Link>)}
            </nav>
            <div className="footer">NIH ChestX-ray14 research prototype<br/>Version 0.1</div>
          </aside>
          <main className="main">
            <header className="topbar">
              <span>Reliability Audit of Chest X-ray Models</span>
              <span className="pill">Research prototype · Not for diagnosis</span>
            </header>
            {children}
          </main>
        </div>
      </body>
    </html>
  );
}
