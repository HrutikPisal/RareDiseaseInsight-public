import type { ReactNode } from "react";

export function TopBar({
  title,
  subtitle,
  right,
}: {
  title: string;
  subtitle?: string;
  right?: ReactNode;
}) {
  return (
    <div className="flex items-center justify-between gap-4 px-9 py-[18px] border-b border-line bg-paper/90 backdrop-blur-sm sticky top-0 z-10">
      <div>
        <div className="font-display text-xl font-semibold">{title}</div>
        {subtitle && (
          <div className="font-mono text-[11px] text-slate mt-0.5">
            {subtitle}
          </div>
        )}
      </div>
      {right && <div className="flex items-center gap-3.5">{right}</div>}
    </div>
  );
}

export function View({ children }: { children: ReactNode }) {
  return (
    <section className="view-enter px-9 pt-8 pb-20 max-w-[1180px]">
      {children}
    </section>
  );
}

export function Hero({ title, lede }: { title: string; lede?: string }) {
  return (
    <>
      <h1 className="font-display font-semibold text-[27px] tracking-tight">
        {title}
      </h1>
      {lede && (
        <p className="text-slate text-[14.5px] mt-1.5 max-w-[60ch] leading-relaxed">
          {lede}
        </p>
      )}
    </>
  );
}

export function Card({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`bg-surface border border-line rounded-[10px] shadow-card ${className}`}
    >
      {children}
    </div>
  );
}

export function SectionLabel({ children }: { children: ReactNode }) {
  return (
    <div className="font-mono text-[10.5px] tracking-wider uppercase text-slate mt-7 mb-1">
      {children}
    </div>
  );
}

export function Pill({
  children,
  dotClassName = "bg-accent",
}: {
  children: ReactNode;
  dotClassName?: string;
}) {
  return (
    <span className="inline-flex items-center gap-1.5 font-mono text-[11px] px-2.5 py-1 rounded-full border border-line text-slate">
      <span className={`w-1.5 h-1.5 rounded-full ${dotClassName}`} />
      {children}
    </span>
  );
}

export function Badge({
  children,
  tone = "ok",
}: {
  children: ReactNode;
  tone?: "ok" | "warn" | "danger";
}) {
  const toneClass =
    tone === "ok"
      ? "bg-accent-soft text-accent"
      : tone === "warn"
      ? "bg-amber-soft text-amber"
      : "bg-danger-soft text-danger";
  return (
    <span
      className={`font-mono text-[10px] px-2 py-[3px] rounded-full inline-flex items-center gap-1 ${toneClass}`}
    >
      {children}
    </span>
  );
}
