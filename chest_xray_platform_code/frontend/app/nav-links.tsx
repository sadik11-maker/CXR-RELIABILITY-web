"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  ChartNoAxesCombined,
  CircleHelp,
  FlaskConical,
  GitCompareArrows,
  ImagePlus,
  LayoutDashboard,
  ScanEye,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";

const links = [
  { label: "Overview", href: "/", icon: Activity },
  { label: "Dashboard", href: "/dashboard", icon: LayoutDashboard },
  { label: "X-ray Analysis", href: "/analyze", icon: ImagePlus },
  { label: "Model Comparison", href: "/compare", icon: GitCompareArrows },
  { label: "Explainability", href: "/explainability", icon: ScanEye },
  { label: "Calibration", href: "/calibration", icon: SlidersHorizontal },
  { label: "Shortcut Audit", href: "/shortcuts", icon: ShieldAlert },
  { label: "Research Results", href: "/research", icon: ChartNoAxesCombined },
  { label: "About Project", href: "/about", icon: CircleHelp },
];

export default function NavLinks() {
  const pathname = usePathname();

  return (
    <nav className="nav" aria-label="Main navigation">
      {links.map(({ label, href, icon: Icon }) => {
        const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
        return (
          <Link key={href} href={href} className={active ? "active" : undefined} aria-current={active ? "page" : undefined}>
            <Icon aria-hidden="true" size={16} strokeWidth={1.8} />
            <span>{label}</span>
          </Link>
        );
      })}
    </nav>
  );
}
