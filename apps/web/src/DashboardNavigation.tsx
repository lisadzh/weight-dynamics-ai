import { useRef } from "react";
import type { KeyboardEvent } from "react";
import "./DashboardNavigation.css";

export type DashboardSection = "profile" | "weight" | "daily" | "forecast";
const sections: { value: DashboardSection; label: string }[] = [
  { value: "profile", label: "Профіль" },
  { value: "weight", label: "Вага" },
  { value: "daily", label: "Щоденні показники" },
  { value: "forecast", label: "Прогноз" },
];
type Props = {
  selected: DashboardSection;
  onSelect: (section: DashboardSection) => void;
};

export default function DashboardNavigation({ selected, onSelect }: Props) {
  const buttons = useRef<Map<DashboardSection, HTMLButtonElement>>(new Map());
  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let next: number;
    switch (event.key) {
      case "ArrowRight": next = (index + 1) % sections.length; break;
      case "ArrowLeft": next = (index - 1 + sections.length) % sections.length; break;
      case "Home": next = 0; break;
      case "End": next = sections.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const section = sections[next];
    if (!section) return;
    onSelect(section.value);
    buttons.current.get(section.value)?.focus({ preventScroll: true });
  }
  return <div className="dashboard-navigation" role="tablist" aria-label="Розділи особистого кабінету">
    {sections.map((section, index) => <button
      key={section.value}
      ref={(element) => { if (element) buttons.current.set(section.value, element); else buttons.current.delete(section.value); }}
      id={`dashboard-tab-${section.value}`}
      className="dashboard-tab"
      type="button"
      role="tab"
      aria-selected={selected === section.value}
      aria-controls={`dashboard-panel-${section.value}`}
      tabIndex={selected === section.value ? 0 : -1}
      onClick={() => onSelect(section.value)}
      onKeyDown={(event) => handleKeyDown(event, index)}
    >{section.label}</button>)}
  </div>;
}
