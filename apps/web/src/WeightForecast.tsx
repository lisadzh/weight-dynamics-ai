import { useEffect, useRef, useState } from "react";

type FeatureImpact = {
  feature_name: string;
  impact_kg: number;
  absolute_impact_kg: number;
};

type Forecast = {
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

export default function WeightForecast({ token, onSessionExpired }: Props) {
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
        throw new Error(
          "Недостатньо даних для прогнозу. Додайте вимірювання ваги та спробуйте ще раз.",
        );
      }

      if (response.status === 503) {
        throw new Error(
          "Модель прогнозування зараз недоступна. Спробуйте пізніше.",
        );
      }

      if (!response.ok) {
        throw new Error("Не вдалося розрахувати прогноз. Спробуйте ще раз.");
      }

      const data: Forecast = await response.json();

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
        Демонстраційна модель навчена на штучних даних. Її результат демонструє
        роботу системи; точність на реальних даних ще не підтверджена.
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

          <h3>Що вплинуло на результат</h3>
          <p className="time-hint">
            Показано {forecast.feature_impacts.length} найсильніших внесків.
            Плюс підвищує прогноз відносно опорного значення моделі, мінус —
            знижує. Це пояснення розрахунку, а не доказ причин зміни ваги.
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
          </details>
        </div>
      )}
    </section>
  );
}
