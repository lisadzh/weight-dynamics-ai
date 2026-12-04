import { useId, useRef, useState } from "react";
import type { ReactNode } from "react";
export default function HelpTip({ label, children }: { label: string; children: ReactNode }) {
  const id = useId();
  const container = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  return <span className="help-tip hover-help" ref={container}
    onMouseEnter={() => setOpen(true)}
    onMouseLeave={() => { if (!container.current?.contains(document.activeElement)) setOpen(false); }}
    onFocus={() => setOpen(true)}
    onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false); }}
    onKeyDown={(event) => { if (event.key === "Escape") { setOpen(false); event.stopPropagation(); } }}>
    <button type="button" className="help-trigger" aria-label={label} aria-describedby={open ? id : undefined} onClick={() => setOpen(true)}>?</button>
    {open && <span id={id} role="tooltip" className="help-tip-body">{children}</span>}
  </span>;
}
