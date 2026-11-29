"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV_ITEMS = [
  {
    href: "/",
    label: "Query",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <circle cx="11" cy="11" r="7" />
        <path d="M21 21l-4.3-4.3" />
      </svg>
    ),
  },
  {
    href: "/trials",
    label: "Trials",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M9 2v6l-5 9a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-5-9V2" />
        <path d="M9 2h6" />
      </svg>
    ),
  },
  {
    href: "/watchlist",
    label: "Watch",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M12 2C6.5 2 2 6.5 2 12" />
        <path d="M12 22a10 10 0 0 0 10-10" />
        <circle cx="12" cy="12" r="3" />
      </svg>
    ),
  },
];

export default function RailNav() {
  const pathname = usePathname();

  return (
    <nav className="bg-ink flex flex-row md:flex-col items-center justify-center md:justify-start gap-1.5 py-2 md:py-5 md:pb-4 px-2 md:px-0 sticky top-0 z-20 w-full md:w-[76px] md:h-screen shrink-0">
      <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-accent to-[#0a4f45] flex items-center justify-center text-white font-mono font-semibold text-[13px] mr-1 md:mr-0 md:mb-7 shadow-[0_0_0_1px_rgba(255,255,255,0.08)] shrink-0">
        RD
      </div>
      <div className="flex flex-row md:flex-col gap-1.5 md:flex-1">
        {NAV_ITEMS.map((item) => {
          const active =
            item.href === "/"
              ? pathname === "/"
              : pathname?.startsWith(item.href);
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`w-[52px] h-[52px] rounded-[9px] flex flex-col items-center justify-center gap-1 text-[9.5px] tracking-wide font-medium transition-colors ${
                active
                  ? "bg-accent-soft text-[#5fd8c4]"
                  : "text-[#8993a8] hover:bg-[#1a2333] hover:text-[#c7cede]"
              }`}
            >
              <span className="w-[19px] h-[19px] [&>svg]:w-full [&>svg]:h-full">
                {item.icon}
              </span>
              {item.label}
            </Link>
          );
        })}
      </div>
      <div className="hidden md:block text-[#4a5468] text-[9px] text-center font-mono leading-relaxed">
        v1
        <br />
        catalog
      </div>
    </nav>
  );
}
