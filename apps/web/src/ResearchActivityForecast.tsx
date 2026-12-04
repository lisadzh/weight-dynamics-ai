import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  ACTIVITY_METRICS, activityError, categoryValues, dateLabel, decimal,
  demoActivityCSV, downloadCSV, hasReadyMean, validActivityForecast,
  validImport, validPreview, validTimezone,
} from "./activityForecastData";
import type {
  ActivityForecast, ActivityImport, ActivityPreview, SourceKind, SourceSelection,
} from "./activityForecastData";
import "./ResearchActivityForecast.css";
import type { SupportActivitySource } from "./supportData";

type Props = { token: string; timezoneName: string; onSessionExpired: () => void; onActivityContext?: (source: SupportActivitySource | null) => void };
type Action = "import" | "preview" | "forecast";
const MAX_BYTES = 2 * 1024 * 1024;

export default function ResearchActivityForecast({ token, timezoneName, onSessionExpired, onActivityContext }: Props) {
  const id = useId();
  const [sourceKind, setSourceKind] = useState<SourceKind>("wearable_export");
  const [sourceName, setSourceName] = useState("");
  const [sourceTimezone, setSourceTimezone] = useState(timezoneName);
  const [file, setFile] = useState<File | null>(null);
  const [importOpen, setImportOpen] = useState(true);
  const [receipt, setReceipt] = useState<ActivityImport | null>(null);
  const [preview, setPreview] = useState<ActivityPreview | null>(null);
  const [forecast, setForecast] = useState<ActivityForecast | null>(null);
  const [busy, setBusy] = useState<Action | null>(null);
  const [error, setError] = useState("");
  const [hint, setHint] = useState("");
  const mounted = useRef(false);
  const request = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const errorElement = useRef<HTMLParagraphElement | null>(null);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; request.current?.abort(); };
  }, []);

  const selection: SourceSelection = { name: sourceName, kind: sourceKind, timezone: sourceTimezone };
  const matchingTimezone = sourceTimezone === timezoneName;
  const validSource = sourceName.trim().length > 0 && sourceName.length <= 120
    && sourceTimezone.length > 0 && validTimezone(sourceTimezone);
  const displayed = forecast?.activity_context ?? preview;
  const ready = preview !== null && hasReadyMean(preview.features);
  const readyCategories = displayed
    ? ACTIVITY_METRICS.filter(({ key }) => categoryValues(displayed.features, key).mean !== null).length : 0;

  function invalidate() {
    onActivityContext?.(null);
    request.current?.abort();
    request.current = null;
    setBusy(null); setError(""); setHint("");
    setPreview(null); setForecast(null); setReceipt(null);
  }

  function active(controller: AbortController) {
    return mounted.current && request.current === controller;
  }

  async function run(
    action: Action,
    url: string,
    options: { method: "GET" | "POST"; body?: FormData | string; json?: boolean },
    accept: (data: unknown) => void,
  ) {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    onActivityContext?.(null);
    setBusy(action); setError(""); setHint("");
    if (action !== "forecast") setPreview(null);
    setForecast(null);
    const timeout = window.setTimeout(() => controller.abort(), 20000);
    try {
      const response = await fetch(url, {
        method: options.method, body: options.body,
        headers: { Authorization: `Bearer ${token}`,
          ...(options.json ? { "Content-Type": "application/json" } : {}) },
        signal: controller.signal,
      });
      if (!active(controller)) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (!response.ok) {
        if (action === "forecast" && response.status === 422) setPreview(null);
        throw new Error(await activityError(response, action));
      }
      const data: unknown = await response.json();
      if (active(controller)) accept(data);
    } catch (caught: unknown) {
      if (active(controller)) {
        const message = controller.signal.aborted
          ? action === "import"
            ? "Підтвердження імпорту не надійшло вчасно. Імпорт міг завершитися: спочатку перевірте дані джерела."
            : "Сервер не відповів вчасно. Спробуйте ще раз."
          : action === "import" && caught instanceof SyntaxError
            ? "Підтвердження імпорту має неочікуваний формат. Файл міг зберегтися -- спочатку перевірте дані джерела."
          : caught instanceof TypeError
            ? action === "import"
              ? "З’єднання перервано. Імпорт міг завершитися: перевірте дані джерела перед повторним завантаженням."
              : "Не вдалося з’єднатися із сервером."
            : caught instanceof Error ? caught.message : "Не вдалося виконати дію.";
        setError(message);
        window.requestAnimationFrame(() => {
          if (active(controller) || request.current === null) {
            errorElement.current?.focus({ preventScroll: true });
          }
        });
      }
    } finally {
      window.clearTimeout(timeout);
      if (request.current === controller) {
        request.current = null;
        if (mounted.current) setBusy(null);
      }
    }
  }

  function chooseFile(chosen: File | null) {
    invalidate();
    if (chosen && (chosen.size === 0 || chosen.size > MAX_BYTES
      || !chosen.name.toLowerCase().endsWith(".csv"))) {
      setFile(null);
      if (fileInput.current) fileInput.current.value = "";
      setError("Оберіть непорожній файл .csv розміром до 2 МіБ.");
      return;
    }
    setFile(chosen);
  }

  function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) return;
    if (!validTimezone(sourceTimezone) || sourceTimezone.length === 0) {
      setError("Укажіть часовий пояс дат у файлі, наприклад Europe/Kyiv.");
      return;
    }
    const body = new FormData();
    body.append("file", file);
    body.append("timezone_name", sourceTimezone);
    void run("import", "/api/v1/activity-imports/csv", { method: "POST", body }, (data) => {
      if (!validImport(data)) {
        throw new Error("Не вдалося перевірити підтвердження. Файл міг бути імпортований -- перевірте дані джерела.");
      }
      setReceipt(data); setImportOpen(false);
      setSourceName(data.source_name); setSourceKind(data.source_kind);
      setSourceTimezone(data.timezone_name);
      setFile(null);
      if (fileInput.current) fileInput.current.value = "";
    });
  }

  function checkData() {
    if (!validSource || busy) return;
    const expected = { ...selection };
    const query = new URLSearchParams({
      source_name: expected.name, source_kind: expected.kind,
      timezone_name: expected.timezone, lag_days: "1",
    });
    void run("preview", `/api/v1/activity-imports/features/preview?${query}`,
      { method: "GET" }, (data) => {
        if (!validPreview(data, expected)) {
          throw new Error("Не вдалося перевірити відповідь для цього джерела. Оновіть дані ще раз.");
        }
        setPreview(data);
        if (expected.timezone === timezoneName) onActivityContext?.({ source_name: expected.name, source_kind: expected.kind });
      });
  }

  function calculate() {
    if (!validSource || !matchingTimezone || !ready || busy) return;
    const expected = { ...selection };
    void run("forecast", "/api/v1/weight-forecasts/research-activity", {
      method: "POST", json: true,
      body: JSON.stringify({ horizon_days: 7, source_kind: expected.kind, source_name: expected.name }),
    }, (data) => {
      if (!validActivityForecast(data, expected)) {
        throw new Error("Не вдалося отримати прогноз на 7 днів за вагою й активністю.");
      }
      setForecast(data);
      onActivityContext?.({ source_name: expected.name, source_kind: expected.kind });
    });
  }

  function downloadExample() {
    if (busy === "import") return;
    if (!validTimezone(sourceTimezone) || !sourceTimezone) {
      setError("Для прикладу спочатку вкажіть часовий пояс.");
      return;
    }
    invalidate();
    setFile(null);
    if (fileInput.current) fileInput.current.value = "";
    setSourceKind("synthetic_demo"); setSourceName("activity_demo_v1");
    downloadCSV(demoActivityCSV(sourceTimezone), "synthetic_activity_demo.csv");
    setHint("Зразок містить штучні дані за 8 днів. Виберіть завантажений файл і натисніть «Зберегти файл».");
  }

  return (
    <section className="wa-panel" aria-labelledby={id + "-title"} aria-busy={busy !== null}>
      <header className="wa-hero">
        <div>
          <h2 id={id + "-title"}>Прогноз за вагою й активністю</h2>
          <p>Завантажте дані з пристрою або виберіть джерело, яке вже додавали.</p>
        </div>
        <span className="wa-horizon">7<span>днів уперед</span></span>
      </header>

      <ol className="wa-steps" aria-label="Етапи розрахунку">
        <li aria-current={!preview && !forecast ? "step" : undefined}>
          <span>1</span><div>Джерело<small>Оберіть або імпортуйте</small></div>
        </li>
        <li aria-current={preview && !forecast ? "step" : undefined}>
          <span>2</span><div>Перевірка<small>Перегляньте спостереження</small></div>
        </li>
        <li aria-current={forecast ? "step" : undefined}>
          <span>3</span><div>Прогноз<small>Порівняйте два розрахунки</small></div>
        </li>
      </ol>

      <div className="wa-source-card">
        <div className="wa-import-settings">
          <h3>Дані активності</h3>
            <div className="wa-field wa-timezone-field">
              <label htmlFor={id + "-timezone"}>Часовий пояс активності</label>
              <input disabled={busy === "import"} id={id + "-timezone"} value={sourceTimezone} maxLength={64}
                placeholder="Europe/Kyiv" autoComplete="off"
                onChange={(e) => { invalidate(); setSourceTimezone(e.target.value); }} />
            </div>
        </div>

        <details className="wa-import-details" open={importOpen}
          onToggle={(e) => setImportOpen(e.currentTarget.open)}>
          <summary>Додати файл активності</summary>
          <div className="wa-import-body">
            <p className="wa-help">Файл має містити добові категорії активності у форматі нижче.
              Наявні дати не перезаписуються; порожні клітинки залишаються пропусками.</p>
            <form onSubmit={upload} className="wa-upload-form">
              <label htmlFor={id + "-file"}>Файл .csv у кодуванні UTF-8, до 2 МіБ</label>
              <input ref={fileInput} id={id + "-file"} type="file" accept=".csv,text/csv"
                disabled={busy === "import"}
                onChange={(e) => chooseFile(e.target.files?.[0] ?? null)} />
              {file && <p className="wa-file-name">{file.name} · {Math.ceil(file.size / 1024)} КіБ</p>}
              <button type="submit" disabled={!file || busy !== null}>
                {busy === "import" ? "Імпортуємо…" : "Зберегти файл"}
              </button>
            </form>
            <div className="wa-example">
              <p>Для пробного розрахунку в окремому обліковому записі можна взяти файл зі штучними даними.</p>
              <button type="button" className="secondary compact" disabled={busy !== null}
                onClick={downloadExample}>Завантажити зразок</button>
            </div>
            <details className="wa-format">
              <summary>Вимоги до файлу</summary>
              <p>Обов’язкові колонки:</p>
              <pre tabIndex={0}>date,lightly_active_minutes,moderately_active_minutes,very_active_minutes,sedentary_minutes,available_at,source_kind,source_name,availability_basis</pre>
              <p className="wa-help">
                Кожен рядок відповідає одному завершеному дню. У полі <code>available_at</code> зазначте час із часовим поясом.
                Значення <code>source_kind</code>: <code>wearable_export</code> для даних із пристрою або <code>synthetic_demo</code> для зразка.
                Значення <code>availability_basis</code>: <code>recorded</code> чи <code>import_receipt</code> для даних із пристрою або <code>synthetic</code> для зразка.
                Назви категорій мають відповідати даним джерела: загальні «активні хвилини» їх не замінюють.
              </p>
            </details>
          </div>
        </details>

        <details className="wa-existing-source">
          <summary>{sourceName ? `Джерело: ${sourceName}` : "Указати вже збережене джерело"}</summary>
        <fieldset className="wa-source-fields" disabled={busy === "import"}>
          <legend className="visually-hidden">Джерело активності</legend>
          <div className="wa-field-grid">
            <div className="wa-field">
              <label htmlFor={id + "-kind"}>Тип даних</label>
              <select id={id + "-kind"} value={sourceKind}
                onChange={(e) => { invalidate(); setSourceKind(e.target.value as SourceKind); }}>
                <option value="wearable_export">Експорт із пристрою</option>
                <option value="synthetic_demo">Штучні дані · демонстрація</option>
              </select>
            </div>
            <div className="wa-field">
              <label htmlFor={id + "-source"}>Точна назва джерела</label>
              <input id={id + "-source"} value={sourceName} maxLength={120}
                placeholder="Заповниться після імпорту" autoComplete="off"
                aria-describedby={id + "-source-help"}
                onChange={(e) => { invalidate(); setSourceName(e.target.value); }} />
            </div>
          </div>
          <p className="wa-help" id={id + "-source-help"}>
            Для вже збережених даних укажіть тип і точну назву джерела.
            Часовий пояс профілю: <strong>{timezoneName}</strong>.
          </p>
        </fieldset>

        </details>

        {sourceKind === "synthetic_demo" && <p className="wa-notice wa-demo-notice">
          <strong>Демонстраційний режим.</strong> Ці дані штучні. Результат перевіряє роботу системи, а не її точність для людини.
        </p>}

        {receipt && <p className="wa-success" role="status">
          Імпорт підтверджено: {receipt.source_rows} дн. · джерело «{receipt.source_name}».
          Тепер перевірте дані для прогнозу.
        </p>}
        <div className="wa-check-row">
          <button type="button" className="secondary" disabled={!validSource || busy !== null}
            onClick={checkData}>{busy === "preview" ? "Перевіряємо…" : "Перевірити дані джерела"}</button>
          <p className="wa-help">Перевіримо, чи достатньо збережених даних для прогнозу.</p>
        </div>
      </div>

      {busy && <p className="wa-progress" role="status">
        {busy === "import" ? "Зберігаємо файл і перевіряємо дати…"
          : busy === "preview" ? "Збираємо доступні спостереження…" : "Розраховуємо прогноз за вагою й активністю…"}
      </p>}
      {hint && <p className="wa-notice" role="status">{hint}</p>}
      {error && <p ref={errorElement} className="error wa-error" role="alert" tabIndex={-1}>{error}</p>}

      {displayed && <div className="wa-data-section" aria-labelledby={id + "-data"}>
        <div className="wa-section-heading">
          <div><p className="wa-overline">ДАНІ ДЛЯ РОЗРАХУНКУ</p>
            <h3 id={id + "-data"}>Що враховуємо</h3></div>
          <span className="wa-coverage-badge">{readyCategories} / 4 середніх готові</span>
        </div>
        <p className="wa-help">
          {dateLabel(displayed.window_start)} -- {dateLabel(displayed.window_end)} · {displayed.observed_calendar_days} із 7 днів мають дані.
          Середнє потребує щонайменше 5 спостережень. Сьогоднішній день не включено.
        </p>
        <div className="wa-metrics">
          {ACTIVITY_METRICS.map(({ key, label }) => {
            const { mean, count } = categoryValues(displayed.features, key);
            return <div className="wa-metric" key={key}>
              <p className="wa-metric-name">{label}</p>
              <p className="wa-metric-value">{mean === null ? "--" : decimal(mean)}
                {mean !== null && <span> хв/день</span>}</p>
              <p className="wa-metric-count">{count} / 7 днів · {mean === null ? "недостатньо для середнього" : "середнє доступне"}</p>
              <div className="wa-coverage-track" aria-hidden="true"><span style={{ width: `${count / 7 * 100}%` }} /></div>
            </div>;
          })}
        </div>
        {!hasReadyMean(displayed.features)
          ? <p className="wa-notice">Поки немає жодного середнього за 5 днів.
              Перевірте назву, тип джерела й часовий пояс або додайте спостереження.</p>
          : !displayed.has_complete_means && <p className="wa-notice wa-partial">
              Частина середніх відсутня. Для цих ознак модель використає медіани з навчальних даних.
              Це заповнення пропусків, а не додаткові спостереження.
            </p>}
        {!matchingTimezone && <p className="wa-notice">
          Часовий пояс джерела відрізняється від профілю ({timezoneName}). Прогноз потребує збігу:
          перевірте налаштування профілю й походження дат. Не змінюйте позначення поясу навмання.
        </p>}
        <button type="button" className="wa-calculate" disabled={!ready || !matchingTimezone || busy !== null}
          onClick={calculate}>{busy === "forecast" ? "Розраховуємо…" : forecast ? "Перерахувати на 7 днів" : "Розрахувати на 7 днів"}</button>
      </div>}

      {forecast && <div className="wa-result" aria-labelledby={id + "-result"}>
        <p className="visually-hidden" role="status">Прогноз готовий: {decimal(forecast.predicted_weight_kg, 2)} кг.</p>
        <div className="wa-section-heading">
          <div><p className="wa-overline">ПРОГНОЗ НА {dateLabel(forecast.target_date).toLocaleUpperCase("uk-UA")}</p>
            <h3 id={id + "-result"}>Результат і базовий прогноз</h3></div>
          {forecast.activity_context.source_kind === "synthetic_demo" && <span className="wa-demo-badge">Штучні вхідні дані</span>}
        </div>
        <div className="wa-result-grid">
          <div className="wa-model-card">
            <p className="wa-result-label">Вага + активність</p>
            <p className="wa-weight">{decimal(forecast.predicted_weight_kg, 2)}<span> кг</span></p>
            <p className="wa-change">{decimal(forecast.prediction_change_from_latest_kg, 2, true)} кг від останньої денної ваги</p>
          </div>
          <div className="wa-baseline-card">
            <p className="wa-result-label">Без зміни останньої ваги</p>
            <p className="wa-weight">{decimal(forecast.persistence_weight_kg, 2)}<span> кг</span></p>
            <p className="wa-help">Остання денна вага як орієнтир для порівняння.</p>
          </div>
        </div>
        <p className="wa-help">Розрахунок: {dateLabel(forecast.feature_date)} · {forecast.observed_weight_days_14} днів із вагою за 14 днів ·
          останній запис: {forecast.latest_weight_age_days} дн. тому.</p>
        <p className="wa-research-note">Результат орієнтовний. Стійку перевагу цієї моделі над прогнозом без зміни останньої ваги
          у проведеному дослідженні не підтверджено.</p>
        <details className="wa-method">
          <summary>Як читати цей прогноз</summary>
          <p>Модель використовує вагу та чотири категорії активності з пристрою.
            Зміна додається до останньої доступної денної ваги -- середнього вимірювань за цю дату.</p>
          <p>Історія ваги й активність підготовлені на один момент часу. Імпортовані записи
            не вважаються відомими системі раніше за час отримання файлу сервером.</p>
          <p>Тут показано вхідні ознаки, а не їхній причинний вплив. Вік, стать і решта показників
            щоденника не входять до цієї моделі. Цей результат не доводить, що зміна активності
            спричинить саме таку зміну ваги.</p>
          <p>Навчальна модель: {forecast.model_kind === "random_forest" ? "випадковий ліс" : "гребенева регресія"}.
            Джерело активності: {forecast.activity_context.source_name} · {forecast.activity_context.timezone_name}.</p>
        </details>
      </div>}
    </section>
  );
}
