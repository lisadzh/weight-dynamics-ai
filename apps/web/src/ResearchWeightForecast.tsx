import { useEffect, useRef, useState } from "react";

type Props = { token: string; onSessionExpired: () => void };
type Impact = {
  feature_name: string;
  feature_value: number;
  reference_value: number;
  impact_kg: number;
};
type Forecast = {
  model_contract: {
    source_kind: "pmdata";
    source_name: string;
    feature_group: "W";
    explanation_method: "median_ablation_delta";
  };
  model_kind: string;
  feature_date: string;
  target_date: string;
  horizon_days: number;
  predicted_weight_kg: number;
  persistence_weight_kg: number;
  prediction_change_from_latest_kg: number;
  observed_weight_days_14: number;
  latest_weight_age_days: number;
  feature_impacts: Impact[];
};

const labels: Record<string, string> = {
  latest_weight_kg: "Остання доступна денна вага",
  latest_weight_age_days: "Давність останньої ваги, днів",
  observed_weight_days_14: "Дні з вимірюваннями за 14 днів",
  weight_mean_14: "Середня вага за 14 днів",
  weight_sd_14: "Мінливість ваги за 14 днів",
  weight_change_first_to_last_14: "Зміна між першою й останньою вагою у вікні",
};

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function validForecast(value: unknown): value is Forecast {
  if (!record(value) || !record(value.model_contract)) return false;
  const scope = value.model_contract;
  return (
    scope.source_kind === "pmdata" && scope.feature_group === "W" &&
    scope.explanation_method === "median_ablation_delta" &&
    typeof scope.source_name === "string" && typeof value.model_kind === "string" &&
    value.horizon_days === 7 && typeof value.feature_date === "string" &&
    /^\d{4}-\d{2}-\d{2}$/.test(value.feature_date) &&
    typeof value.target_date === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value.target_date) &&
    [value.predicted_weight_kg, value.persistence_weight_kg].every(
      (n) => typeof n === "number" && Number.isFinite(n) && n > 0,
    ) &&
    [value.prediction_change_from_latest_kg, value.observed_weight_days_14,
      value.latest_weight_age_days].every((n) => typeof n === "number" && Number.isFinite(n)) &&
    Array.isArray(value.feature_impacts) && value.feature_impacts.length > 0 && value.feature_impacts.length <= 6 &&
    value.feature_impacts.every((item: unknown) => record(item) &&
      typeof item.feature_name === "string" && item.feature_name in labels &&
      [item.feature_value, item.reference_value, item.impact_kg].every(
        (n) => typeof n === "number" && Number.isFinite(n),
      ))
  );
}

function number(value: number, signed = false) {
  return value.toLocaleString("uk-UA", {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
    signDisplay: signed ? "exceptZero" : "auto",
  });
}

function featureValue(name: string, value: number) {
  const days = name === "latest_weight_age_days" || name === "observed_weight_days_14";
  return days
    ? `${value.toLocaleString("uk-UA", { maximumFractionDigits: 1 })} дн.`
    : `${number(value)} кг`;
}

function impact(value: number) {
  return value.toLocaleString("uk-UA", {
    minimumFractionDigits: 3, maximumFractionDigits: 3, signDisplay: "exceptZero",
  });
}

function date(value: string) {
  const [year, month, day] = value.split("-").map(Number);
  return new Date(year, month - 1, day).toLocaleDateString("uk-UA", {
    day: "numeric", month: "long", year: "numeric",
  });
}

async function responseError(response: Response) {
  const body: unknown = await response.json().catch(() => null);
  const detail = record(body) && record(body.detail) ? body.detail : null;
  const code = detail?.code;
  if (code === "research_weight_history_required") {
    return "Потрібно щонайменше 5 днів із вимірюваннями за останні 14 днів. Остання вага має бути не старша за 7 днів.";
  }
  if (code === "research_snapshot_changed_retry") {
    return "Під час розрахунку записи змінилися. Спробуйте розрахувати прогноз ще раз.";
  }
  if (code === "research_model_not_configured") {
    return "Дослідницьку модель ще не налаштовано на сервері.";
  }
  if (code === "unsupported_forecast_horizon") {
    return "Налаштована модель не підтримує прогноз на 7 днів.";
  }
  return response.status === 503
    ? "Дослідницька модель тимчасово недоступна. Перевірте налаштування сервера."
    : "Не вдалося розрахувати прогноз. Спробуйте ще раз.";
}

export default function ResearchWeightForecast({ token, onSessionExpired }: Props) {
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const mounted = useRef(false);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; request.current?.abort(); };
  }, []);

  async function calculate() {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true); setError(""); setForecast(null);
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    try {
      const response = await fetch("/api/v1/weight-forecasts/research", {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify({ horizon_days: 7, explanation_top_n: 6 }),
        signal: controller.signal,
      });
      if (!mounted.current || request.current !== controller) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (!response.ok) throw new Error(await responseError(response));
      const data: unknown = await response.json();
      if (!validForecast(data)) throw new Error("Не вдалося перевірити відповідь дослідницької моделі.");
      if (mounted.current && request.current === controller) setForecast(data);
    } catch (caught: unknown) {
      if (mounted.current && request.current === controller) {
        setError(controller.signal.aborted ? "Сервер не відповів вчасно. Спробуйте ще раз."
          : caught instanceof TypeError ? "Не вдалося з’єднатися із сервером."
          : caught instanceof Error ? caught.message : "Не вдалося розрахувати прогноз.");
      }
    } finally {
      window.clearTimeout(timeout);
      if (request.current === controller) {
        request.current = null;
        if (mounted.current) setBusy(false);
      }
    }
  }

  const maximum = Math.max(...(forecast?.feature_impacts.map((item) => Math.abs(item.impact_kg)) ?? []), 0.001);

  return (
    <section className="forecast-section" aria-labelledby="research-forecast-title" aria-busy={busy}>
      <p className="eyebrow">ДОСЛІДНИЦЬКА МОДЕЛЬ · PMData</p>
      <h2 id="research-forecast-title">Погляд на тиждень уперед</h2>
      <p className="time-hint">Прогноз за історією ваги та порівняння з припущенням, що остання денна вага не зміниться.</p>
      <p className="research-model-notice">
        Модель навчена на даних PMData. Точність для нових користувачів і ручних вимірювань не підтверджена окремим дослідженням.
        У цьому прогнозі використовуються лише вимірювання ваги; вік, стать і щоденні показники не входять до моделі W.
      </p>
      <button type="button" className="forecast-action" disabled={busy} onClick={calculate}>
        {busy ? "Розраховуємо…" : forecast ? "Перерахувати прогноз" : "Розрахувати на 7 днів"}
      </button>
      {busy && <p role="status">Розраховуємо прогноз і чутливість моделі…</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {forecast && <div className="forecast-result">
        <p role="status" className="visually-hidden">Прогноз готовий: {number(forecast.predicted_weight_kg)} кг.</p>
        <p className="forecast-date">На {date(forecast.target_date)}</p>
        <div className="research-comparison">
          <div className="forecast-summary">
            <p className="research-card-label">Дослідницька модель</p>
            <p className="forecast-number">{number(forecast.predicted_weight_kg)}<span> кг</span></p>
            <p className="time-hint">Зміна від останньої денної ваги: {number(forecast.prediction_change_from_latest_kg, true)} кг</p>
          </div>
          <div className="forecast-summary research-baseline">
            <p className="research-card-label">Без зміни останньої ваги</p>
            <p className="forecast-number">{number(forecast.persistence_weight_kg)}<span> кг</span></p>
            <p className="time-hint">Persistence — базовий прогноз для порівняння, а не додаткова ML-модель.</p>
          </div>
        </div>
        <p className="time-hint">Дата розрахунку: {date(forecast.feature_date)} · Днів із вагою за 14 днів: {forecast.observed_weight_days_14} · Давність останньої ваги: {forecast.latest_weight_age_days} дн.</p>
        <h3>До чого чутливий прогноз зміни</h3>
        <p className="time-hint">Кожен показник окремо замінюємо його медіаною з навчальних даних. Плюс означає вищий прогноз зміни з поточним значенням, мінус — нижчий. Це не доказ причин і не перелік змін, які потрібно зробити.</p>
        <ul className="impact-list">
          {forecast.feature_impacts.map((item) => {
            const width = Math.min(50, Math.abs(item.impact_kg) / maximum * 50);
            return <li key={item.feature_name} className="impact-item">
              <div className="impact-heading"><span>{labels[item.feature_name]}</span>
                <strong className={item.impact_kg < 0 ? "impact-minus" : "impact-plus"}>{impact(item.impact_kg)} кг</strong></div>
              <p className="research-reference">Поточне значення: {featureValue(item.feature_name, item.feature_value)} · Опорне: {featureValue(item.feature_name, item.reference_value)}</p>
              <div className="impact-track" aria-hidden="true"><span className={`impact-bar ${item.impact_kg < 0 ? "minus" : "plus"}`}
                style={{ width: `${width}%`, left: `${item.impact_kg < 0 ? 50 - width : 50}%` }} /></div>
            </li>;
          })}
        </ul>
        <details className="forecast-details"><summary>Як читати результат</summary>
          <p>Прогноз ваги — остання доступна денна вага плюс зміна, розрахована моделлю. Денна вага є середнім доступних вимірювань за цю дату.</p>
          <p>Заміни ознак створюють умовні поєднання показників. Їхні ефекти не зобов’язані складатися в загальну зміну. Це аналіз чутливості, а не SHAP чи медична рекомендація.</p>
          <p>У проведеному дослідженні стійку перевагу ML над Persistence не підтверджено. Порівняння показує різні способи розрахунку, а не гарантію кращої точності.</p>
          <p>Джерело: {forecast.model_contract.source_name} · Модель: {forecast.model_kind === "random_forest" ? "Random Forest" : "Ridge"} · Горизонт: {forecast.horizon_days} днів.</p>
        </details>
      </div>}
    </section>
  );
}
