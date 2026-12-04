import { useEffect, useId, useRef } from "react";
import type { ReactNode } from "react";
export default function MeasurementDialog({ title, children, onCancel }: { title: string; children: ReactNode; onCancel: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null); const heading = useRef<HTMLHeadingElement>(null); const id = useId();
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) { element.showModal(); heading.current?.focus(); }
    return () => { if (element?.open) element.close(); };
  }, []);
  return <dialog ref={dialog} className="measurement-dialog" aria-labelledby={id}
    onCancel={(event) => { event.preventDefault(); if (!dialog.current?.querySelector('[aria-busy="true"]')) onCancel(); }}>
    <h3 id={id} ref={heading} tabIndex={-1}>{title}</h3>{children}
  </dialog>;
}
