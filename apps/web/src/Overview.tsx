import { useEffect, useState } from "react";
import type { DashboardSection } from "./DashboardNavigation";
import WeightChart from "./WeightChart";
import Icon from "./Icon";
import HelpTip from "./HelpTip";
import { summarizeOverview, validMeasurement } from "./overviewData";
import type { OverviewMeasurement } from "./overviewData";
const decimal = (n: number) => n.toLocaleString("uk-UA", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
export default function Overview({ token, timezone, onSessionExpired, onNavigate }: {
  token: string; timezone: string; onSessionExpired: () => void; onNavigate: (section: DashboardSection) => void;
}) {
  const [state, setState] = useState<{ rows: OverviewMeasurement[]; error: string; now: Date } | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController(); let active = true;
    const now = new Date(); const timeout = window.setTimeout(() => controller.abort(), 15000);
    void (async () => {
      try {
        const rows: OverviewMeasurement[] = []; const seen = new Set<string>(); let total: number | null = null;
        for (let offset = 0; ; offset += 500) {
          if (offset >= 10000) throw new Error("Забагато записів для огляду. Перегляньте історію ваги.");
          const params = new URLSearchParams({ limit: "500", offset: String(offset), measured_from: new Date(now.getTime() - 16 * 86400000).toISOString(), measured_to: now.toISOString() });
          const response = await fetch(`/api/v1/weight-measurements?${params}`, { headers: { Authorization: `Bearer ${token}` }, signal: controller.signal });
          if (!active) return;
          if (response.status === 401) { onSessionExpired(); return; }
          if (!response.ok) throw new Error("Не вдалося завантажити огляд.");
          const value: unknown = await response.json();
          if (!value || typeof value !== "object" || !("items" in value) || !Array.isArray(value.items)
            || !("total" in value) || typeof value.total !== "number" || !Number.isSafeInteger(value.total) || value.total < 0
            || !("offset" in value) || value.offset !== offset || !value.items.every(validMeasurement)) throw new Error("Не вдалося перевірити дані огляду.");
          if (total !== null && total !== value.total) throw new Error("Історія змінилася під час завантаження. Оновіть огляд.");
          total = value.total;
          for (const row of value.items) { if (seen.has(row.id)) throw new Error("Історія змінилася. Оновіть огляд."); seen.add(row.id); rows.push(row); }
          if (rows.length === total) break;
          if (rows.length > total || value.items.length !== 500) throw new Error("Не вдалося отримати повний огляд.");
        }
        if (active) setState({ rows, error: "", now });
      } catch (caught) {
        if (active) setState({ rows: [], error: caught instanceof Error && caught.name !== "AbortError" ? caught.message : "Огляд не завантажився вчасно. Спробуйте ще раз.", now });
      } finally { window.clearTimeout(timeout); }
    })();
    return () => { active = false; controller.abort(); window.clearTimeout(timeout); };
  }, [token, timezone, attempt, onSessionExpired]);
  if (!state) return <p role="status" className="loading-note">Збираємо вашу історію…</p>;
  if (state.error) return <div className="error" role="alert">{state.error}<button className="secondary compact" type="button" onClick={() => { setState(null); setAttempt((x) => x + 1); }}>Оновити</button></div>;
  const summary = summarizeOverview(state.rows, state.now, timezone);
  const latest = summary.recent[0];
  return <>
    <div className="overview-facts">
      <div><span className="fact-label">Останній запис за 14 днів</span><strong>{latest ? decimal(Number(latest.weight_kg)) : "-"}<small>{latest ? "кг" : ""}</small></strong><span className="fact-caption">{latest ? new Date(latest.measured_at).toLocaleString("uk-UA", { timeZone: timezone, dateStyle: "medium", timeStyle: "short" }) : "Нових вимірювань поки немає"}</span></div>
      <div><span className="fact-label">Середнє за 7 днів <HelpTip label="Як обчислено середню вагу">Спочатку обчислюємо середню вагу кожної дати, потім середнє за датами з вимірюваннями. Дні без записів не вважаємо нулями.</HelpTip></span><strong>{summary.mean7 === null ? "-" : decimal(summary.mean7)}<small>{summary.mean7 === null ? "" : "кг"}</small></strong><span className="fact-caption">За {summary.observedDays7} днями зі спостереженнями</span></div>
      <div><span className="fact-label">Ваша історія за 14 днів</span><strong>{summary.observedDays14}<small>днів із записами</small></strong><span className="fact-caption">Кілька вимірювань за день = одна дата</span></div>
    </div>
    <div className="overview-main-grid"><div className="overview-plot">
      <WeightChart measurements={summary.recent} timezoneName={timezone} compact />
      <button className="text-button" type="button" onClick={() => onNavigate("weight")}>Переглянути всі записи <Icon name="arrow" /></button>
    </div><aside className="overview-next">
      <h2>Прогноз на 7 днів</h2>
      <p>Використайте збережену історію ваги. Для основного прогнозу імпорт файлів не потрібний.</p>
      <button type="button" onClick={() => onNavigate("forecast")}>До прогнозу <Icon name="arrow" /></button>

      <div className="overview-method"><HelpTip label="Які дані потрібні для прогнозу">Потрібно щонайменше 5 дат із вагою за 14 днів; остання вага - не старша 7 днів. Вік, стать і ручний щоденник не входять до поточної моделі. Остаточну готовність перевіряє сервер.</HelpTip><button type="button" className="text-button" onClick={() => onNavigate("science")}>Як працює розрахунок</button></div>
    </aside></div>
    <div className="overview-refresh"><p className="overview-footnote">Оновлено {state.now.toLocaleString("uk-UA", { timeZone: timezone, dateStyle: "short", timeStyle: "short" })} · {timezone}. Середнє лише за днями з даними.</p><button type="button" className="text-button" onClick={() => { setState(null); setAttempt((x) => x + 1); }}>Оновити огляд</button></div>
  </>;
}
