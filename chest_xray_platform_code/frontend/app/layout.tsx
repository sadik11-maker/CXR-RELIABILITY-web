import type { Metadata } from "next";
import "./globals.css";
import NavLinks from "./nav-links";
import { ShieldCheck } from "lucide-react";

export const metadata: Metadata = {
  title: "CXR Reliability Audit",
  description: "Research platform for chest X-ray model reliability analysis",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <div className="shell">
          <aside className="sidebar">
            <a className="brand" href="/" aria-label="CXR Reliability home">CXR <span>RELIABILITY</span></a>
            <div className="navlabel">Research workspace</div>
            <NavLinks />
            <div className="footer">NIH ChestX-ray14<br />Research workspace · v0.1</div>
          </aside>
          <main className="main">
            <header className="topbar">
              <span>Reliability audit <span className="topbar-divider">/</span> Chest X-ray models</span>
              <span className="pill"><ShieldCheck aria-hidden="true" size={13} /> Research only · Not for diagnosis</span>
            </header>
            {children}
          </main>
        </div>
      </body>
    </html>
  );
}
