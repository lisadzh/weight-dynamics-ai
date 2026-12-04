import { useRef } from "react";
import type { KeyboardEvent } from "react";
import Icon from "./Icon";
import "./DashboardNavigation.css";
export type DashboardSection = "overview" | "profile" | "weight" | "daily" | "forecast" | "science";
const sections: { value: DashboardSection; label: string; caption: string }[] = [
  { value: "overview", label: "Мій огляд", caption: "Головне на сьогодні" },
  { value: "weight", label: "Історія ваги", caption: "Записи й динаміка" },
  { value: "daily", label: "Щоденник", caption: "Рух, харчування, відпочинок" },
  { value: "forecast", label: "Прогноз", caption: "Погляд уперед" },
  { value: "profile", label: "Мій профіль", caption: "Дані й налаштування" },
  { value: "science", label: "Як це працює", caption: "Методи та дослідження" },
];
export default function DashboardNavigation({ selected, onSelect }: { selected: DashboardSection; onSelect: (section: DashboardSection) => void }) {
  const buttons = useRef<Map<DashboardSection, HTMLButtonElement>>(new Map());
  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const offset = event.key === "ArrowDown" || event.key === "ArrowRight" ? 1 : event.key === "ArrowUp" || event.key === "ArrowLeft" ? -1 : 0;
    let next: number;
    if (event.key === "Home") next = 0;
    else if (event.key === "End") next = sections.length - 1;
    else if (offset) next = (index + offset + sections.length) % sections.length;
    else return;
    event.preventDefault(); const section = sections[next];
    onSelect(section.value); buttons.current.get(section.value)?.focus({ preventScroll: true });
  }
  return <div className="dashboard-navigation" role="tablist" aria-orientation="vertical" aria-label="Розділи кабінету">
    {sections.map((section, index) => <button key={section.value}
      ref={(element) => { if (element) buttons.current.set(section.value, element); else buttons.current.delete(section.value); }}
      id={`dashboard-tab-${section.value}`} className="dashboard-tab" type="button" role="tab"
      aria-selected={selected === section.value} aria-controls={`dashboard-panel-${section.value}`}
      tabIndex={selected === section.value ? 0 : -1} onClick={() => onSelect(section.value)} onKeyDown={(event) => handleKeyDown(event, index)}>
      <Icon name={section.value} /><span>{section.label}<small>{section.caption}</small></span>
    </button>)}
  </div>;
}
