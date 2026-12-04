import { useEffect, useRef, useState } from "react";
import ResearchWeightForecast from "./ResearchWeightForecast";
import ResearchActivityForecast from "./ResearchActivityForecast";
import HelpTip from "./HelpTip";
import type { SupportActivitySource } from "./supportData";
import "./ResearchWeightForecast.css";

type FeatureImpact = {
  feature_name: string;
  impact_kg: number;
  absolute_impact_kg: number;
};

type ModelContract = {
  contract_version: 1;
  source_kind: "synthetic" | "research";
  source_name: string;
  supported_horizon_days: number[];
  minimum_weight_days: number;
  explanation_method: "zero_ablation_transformed";
};

type Forecast = {
  model_contract: ModelContract;
  model_kind: string;
  feature_date: string;
  target_date: string;
  horizon_days: number;
  predicted_weight_kg: number;
  reference_weight_kg: number;
  prediction_change_from_reference_kg: number;
  feature_impacts: FeatureImpact[];
};

type Props = {
  onActivityContext?: (source: SupportActivitySource | null) => void;
  timezoneName?: string;
  token: string;
  onSessionExpired: () => void;
};

const FEATURE_LABELS: Record<string, string> = {
  weight_mean_7d_kg: "Середня вага за 7 днів",
  weight_mean_14d_kg: "Середня вага за 14 днів",
  weight_mean_28d_kg: "Середня вага за 28 днів",
  target_year_day_sin: "Календарна сезонність дати прогнозу (sin)",
  target_year_day_cos: "Календарна сезонність дати прогнозу (cos)",
  feature_year_day_sin: "Календарна сезонність дати розрахунку (sin)",
  feature_year_day_cos: "Календарна сезонність дати розрахунку (cos)",
};

function formatDate(value: string) {
  const [year, month, day] = value.split("-").map(Number);

  return new Date(year, month - 1, day).toLocaleDateString("uk-UA", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}

function formatWeight(value: number) {
  return value.toLocaleString("uk-UA", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function formatImpact(value: number) {
  return value.toLocaleString("uk-UA", {
    minimumFractionDigits: 3,
    maximumFractionDigits: 3,
    signDisplay: "exceptZero",
  });
}

async function readErrorCode(response: Response): Promise<string | null> {
  const payload: unknown = await response.json().catch(() => null);
  if (typeof payload !== "object" || payload === null || !("detail" in payload)) {
    return null;
  }
  const detail = payload.detail;
  if (typeof detail !== "object" || detail === null || !("code" in detail)) {
    return null;
  }
  return typeof detail.code === "string" ? detail.code : null;
}

function DemoWeightForecast({ token, onSessionExpired }: Props) {
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const mounted = useRef(false);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    mounted.current = true;

    return () => {
      mounted.current = false;
      request.current?.abort();
    };
  }, []);

  async function calculateForecast() {
    if (busy) return;

    setBusy(true);
    setError("");
    setForecast(null);

    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 15000);

    try {
      const response = await fetch("/api/v1/weight-forecasts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          horizon_days: 7,
          explanation_top_n: 5,
        }),
        signal: controller.signal,
      });

      if (!mounted.current) return;

      if (response.status === 401) {
        onSessionExpired();
        return;
      }

      if (response.status === 422) {
        const code = await readErrorCode(response);
        if (code === "unsupported_forecast_horizon") {
          throw new Error("Обрана модель не підтримує горизонт цього прогнозу.");
        }
        throw new Error(
          "Недостатньо даних для прогнозу. Додайте вимірювання ваги та спробуйте ще раз.",
        );
      }

      if (response.status === 503) {
        const code = await readErrorCode(response);
        if (code === "forecast_contract_missing") {
          throw new Error("Відомості про модель недоступні. Прогноз тимчасово вимкнено.");
        }
        throw new Error(
          "Модель прогнозування зараз недоступна. Спробуйте пізніше.",
        );
      }

      if (!response.ok) {
        throw new Error("Не вдалося розрахувати прогноз. Спробуйте ще раз.");
      }

      const data: Forecast = await response.json();
      if (
        !data.model_contract ||
        data.model_contract.contract_version !== 1 ||
        !["synthetic", "research"].includes(data.model_contract.source_kind) ||
        !Array.isArray(data.model_contract.supported_horizon_days) ||
        !data.model_contract.supported_horizon_days.includes(data.horizon_days)
      ) {
        throw new Error("Не вдалося перевірити відомості про модель. Спробуйте пізніше.");
      }

      if (mounted.current) {
        setForecast(data);
      }
    } catch (caught: unknown) {
      if (mounted.current) {
        setError(
          controller.signal.aborted
            ? "Розрахунок не завершився вчасно. Спробуйте ще раз."
            : caught instanceof TypeError
              ? "Не вдалося з’єднатися із сервером."
              : caught instanceof Error
                ? caught.message
                : "Не вдалося розрахувати прогноз.",
        );
      }
    } finally {
      window.clearTimeout(timeout);

      if (request.current === controller) {
        request.current = null;
      }

      if (mounted.current) {
        setBusy(false);
      }
    }
  }

  const maxImpact = Math.max(
    ...(forecast?.feature_impacts.map((item) => item.absolute_impact_kg) ?? []),
    0.001,
  );

  return (
    <section className="forecast-section" aria-labelledby="forecast-title">
      <p className="eyebrow">ПОГЛЯД НА ТИЖДЕНЬ УПЕРЕД</p>
      <h2 id="forecast-title">Прогноз ваги</h2>
      <p className="time-hint">
        Розрахуйте вагу на дату через 7 днів за вашою історією. Після нового
        вимірювання прогноз потрібно розрахувати знову.
      </p>

      <p className="demo-notice">
        {forecast
          ? forecast.model_contract.source_kind === "synthetic"
            ? "Демонстраційна модель навчена на штучних даних. Результат показує роботу системи; точність на реальних даних не підтверджена."
            : "Дослідницька модель. Точність для нових користувачів потребує окремої перевірки."
          : "Після розрахунку буде показано джерело моделі. Демонстраційні та дослідницькі результати мають різні обмеження."}
      </p>

      <button
        type="button"
        className="forecast-action"
        onClick={calculateForecast}
        disabled={busy}
      >
        {busy
          ? "Розраховуємо…"
          : forecast
            ? "Перерахувати прогноз"
            : "Розрахувати на 7 днів"}
      </button>

      {busy && <p role="status">Модель розраховує прогноз і пояснення…</p>}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {forecast && (
        <div className="forecast-result">
          <p className="visually-hidden" role="status">
            Прогноз готовий: {formatWeight(forecast.predicted_weight_kg)} кг на{" "}
            {formatDate(forecast.target_date)}.
          </p>

          <div className="forecast-summary">
            <p className="forecast-date">
              На {formatDate(forecast.target_date)}
            </p>
            <p className="forecast-number">
              {formatWeight(forecast.predicted_weight_kg)}
              <span> кг</span>
            </p>
            <p className="time-hint">
              Дата розрахунку: {formatDate(forecast.feature_date)}
              {" · "}Горизонт: {forecast.horizon_days} днів
            </p>
          </div>

          <h3>Пояснення розрахунку</h3>
          <p className="time-hint">
            Показано {forecast.feature_impacts.length} найбільших змін прогнозу
            при заміні однієї ознаки опорним значенням. Плюс означає вищий
            прогноз із поточним значенням ознаки, мінус - нижчий. Це перевірка
            чутливості моделі, а не доказ причин зміни ваги.
          </p>

          <ul className="impact-list">
            {forecast.feature_impacts.map((item) => {
              const negative = item.impact_kg < 0;
              const width = Math.min(
                50,
                (item.absolute_impact_kg / maxImpact) * 50,
              );

              return (
                <li key={item.feature_name} className="impact-item">
                  <div className="impact-heading">
                    <span>
                      {FEATURE_LABELS[item.feature_name] ?? item.feature_name}
                    </span>
                    <strong
                      className={negative ? "impact-minus" : "impact-plus"}
                    >
                      {formatImpact(item.impact_kg)} кг
                    </strong>
                  </div>
                  <div className="impact-track" aria-hidden="true">
                    <span
                      className={`impact-bar ${negative ? "minus" : "plus"}`}
                      style={{
                        width: `${width}%`,
                        left: `${negative ? 50 - width : 50}%`,
                      }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>

          <details className="forecast-details">
            <summary>Як читати прогноз</summary>
            <p>
              Опорне значення моделі:{" "}
              {formatWeight(forecast.reference_weight_kg)} кг. Воно не є вашим
              останнім вимірюванням.
            </p>
            <p>
              Відхилення прогнозу від опорного значення:{" "}
              {formatImpact(forecast.prediction_change_from_reference_kg)} кг. У
              списку показана лише частина внесків, тому їх сума може
              відрізнятися від цього відхилення.
            </p>
            <p>Модель: {forecast.model_kind}.</p>
            <p>
              Дані для навчання:{" "}
              {forecast.model_contract.source_kind === "synthetic"
                ? "штучні (демонстрація)"
                : "дослідницькі"}.
              {" "}Доступні горизонти (днів):{" "}
              {forecast.model_contract.supported_horizon_days.join(", ")}.
            </p>
            <p>
              Метод пояснення: почергова заміна перетворених ознак нулем.
              Для нелінійної моделі ці зміни не обов’язково складаються у
              відхилення від опорної ваги.
            </p>
          </details>
        </div>
      )}
    </section>
  );
}

export default function WeightForecast(props: Props) {
  const [mode, setMode] = useState<"research" | "activity" | "demo">("research");

  return (
    <>
      <div className="forecast-current-source"><strong>{mode === "research" ? "За вашою історією ваги" : mode === "activity" ? "Вага та дані пристрою" : "Демонстраційна модель"}</strong><HelpTip label="Що враховує основний прогноз">Історію вимірювань за 14 днів. Ручний щоденник, вік, стать і зріст не входять до поточної моделі. Додатковий режим із даними пристрою доступний нижче.</HelpTip>{mode !== "research" && <button type="button" className="text-button" onClick={() => { props.onActivityContext?.(null); setMode("research"); }}>Повернутися до історії ваги</button>}</div>
      {mode === "activity" ? (
        <ResearchActivityForecast
          key={`${props.token}:${props.timezoneName ?? "UTC"}`}
          onActivityContext={props.onActivityContext}
          token={props.token} timezoneName={props.timezoneName ?? "UTC"}
          onSessionExpired={props.onSessionExpired} />
      ) : mode === "research" ? (
        <ResearchWeightForecast {...props} />
      ) : (
        <DemoWeightForecast {...props} />
      )}
      <details className="forecast-advanced forecast-device"><summary>Додатково: дані пристрою та дослідницькі режими</summary>
        <p><strong>Необов’язковий режим.</strong> Використовує чотири окремі категорії активності з пристрою. Загальні активні хвилини з ручного щоденника не замінюють ці дані.</p>
        <button type="button" className="secondary" aria-pressed={mode === "activity"} onClick={() => { props.onActivityContext?.(null); setMode("activity"); }}>Використати дані пристрою</button>
        <details><summary>Демонстраційна модель на штучних даних</summary><p>Для технічної перевірки системи. Потрібен окремо налаштований демонстраційний артефакт; цей режим не підтверджує точності на реальних даних.</p><button type="button" className="secondary" onClick={() => { props.onActivityContext?.(null); setMode("demo"); }}>Відкрити демонстрацію</button></details>
      </details>
    </>
  );
}
