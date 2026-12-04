export default function Brand({ compact = false }: { compact?: boolean }) {
  return <div className={`wd-brand wd-brand-type${compact ? " wd-brand-compact" : ""}`} aria-label="Weight Dynamics">
    <svg className="brand-dial" viewBox="0 0 48 48" aria-hidden="true">
      <path d="M7 35a20 20 0 1 1 34 0" fill="none" stroke="currentColor" strokeWidth="2" />
      <path d="M24 5v5M9 13l4 4M39 13l-4 4M4 27h6M38 27h6" stroke="currentColor" strokeWidth="2" />
      <path d="m24 27 8-13" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
      <circle cx="24" cy="27" r="4" fill="var(--rose)" />
      <path d="M13 39h22" stroke="currentColor" strokeWidth="2" />
    </svg>
    <span className="wd-wordmark">Weight<span>Dynamics</span></span>
  </div>;
}
