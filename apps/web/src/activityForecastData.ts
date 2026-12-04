/** Public API checks shared by the activity import, preview and forecast UI. */
export const ACTIVITY_METRICS = [
  { key: "lightly_active_minutes", label: "Легка активність", short: "Легка" },
  { key: "moderately_active_minutes", label: "Помірна активність", short: "Помірна" },
  { key: "very_active_minutes", label: "Інтенсивна активність", short: "Інтенсивна" },
  { key: "sedentary_minutes", label: "Сидячий час", short: "Сидячий час" },
] as const;

export type SourceKind = "wearable_export" | "synthetic_demo";
export type SourceSelection = { name: string; kind: SourceKind; timezone: string };
type Metric = (typeof ACTIVITY_METRICS)[number]["key"];
export type ActivityFeatures = Record<`activity_${Metric}_mean_7`, number | null>
  & Record<`activity_${Metric}_observed_days_7`, number>;
export type ActivityContext = {
  source_kind: SourceKind;
  source_name: string;
  timezone_name: string;
  window_start: string;
  window_end: string;
  used_import_ids: string[];
  observed_calendar_days: number;
  has_complete_means: boolean;
  availability_policy: "not_before_import_receipt";
  features: ActivityFeatures;
};
export type ActivityPreview = ActivityContext & {
  mode: "preview_only";
  feature_schema: "pmdata_activity_v1";
  cutoff: string;
  lag_days: 1;
};
export type ActivityImport = {
  id: string; source_kind: SourceKind; source_name: string;
  source_sha256: string; timezone_name: string; source_rows: number;
  received_at: string; availability_basis: "recorded" | "import_receipt" | "synthetic";
};
export type ActivityForecast = {
  model_contract: {
    source_kind: "pmdata"; source_name: string; feature_group: "WA";
    feature_schema: "pmdata_numeric_v1"; activity_lag_days: 1;
    target_definition: "weight_change_from_latest_kg";
  };
  model_kind: "ridge" | "random_forest";
  artifact_format_version: 1; generated_at: string; feature_date: string;
  target_date: string; horizon_days: 7; predicted_weight_kg: number;
  persistence_weight_kg: number; prediction_change_from_latest_kg: number;
  observed_weight_days_14: number; latest_weight_age_days: number;
  activity_context: ActivityContext & { missing_activity_mean_features: string[] };
};

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}
function integer(value: unknown, low: number, high: number): value is number {
  return finite(value) && Number.isInteger(value) && value >= low && value <= high;
}
function name(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0 && value.length <= 120;
}
function uuid(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(value);
}
function timestamp(value: unknown): value is string {
  return typeof value === "string" && /T.*(?:Z|[+-]\d{2}:\d{2})$/.test(value)
    && Number.isFinite(Date.parse(value));
}
function calendar(value: unknown): value is string {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const parsed = new Date(value + "T00:00:00Z");
  return Number.isFinite(parsed.getTime()) && parsed.toISOString().slice(0, 10) === value;
}
export function shiftDate(value: string, offset: number): string {
  const date = new Date(value + "T00:00:00Z");
  date.setUTCDate(date.getUTCDate() + offset);
  return date.toISOString().slice(0, 10);
}
export function validTimezone(value: string): boolean {
  try { new Intl.DateTimeFormat("uk-UA", { timeZone: value }); return value.length <= 64; }
  catch { return false; }
}
export function localDate(instant: string, timezone: string): string {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit",
  }).formatToParts(new Date(instant));
  return ["year", "month", "day"].map((key) => parts.find((p) => p.type === key)?.value).join("-");
}
export function categoryValues(features: ActivityFeatures, metric: Metric) {
  return {
    mean: features[`activity_${metric}_mean_7`],
    count: features[`activity_${metric}_observed_days_7`],
  };
}
export function missingMeans(features: ActivityFeatures): string[] {
  return ACTIVITY_METRICS.filter(({ key }) => categoryValues(features, key).mean === null)
    .map(({ key }) => `activity_${key}_mean_7`);
}
export function hasReadyMean(features: ActivityFeatures): boolean {
  return missingMeans(features).length < ACTIVITY_METRICS.length;
}
function validContext(value: unknown, expected: SourceSelection): value is ActivityContext & Record<string, unknown> {
  if (!record(value) || !record(value.features)) return false;
  if (value.source_kind !== expected.kind || value.source_name !== expected.name
    || value.timezone_name !== expected.timezone
    || value.availability_policy !== "not_before_import_receipt"
    || !calendar(value.window_start) || !calendar(value.window_end)
    || shiftDate(value.window_start, 6) !== value.window_end
    || !integer(value.observed_calendar_days, 0, 7)
    || !Array.isArray(value.used_import_ids) || !value.used_import_ids.every(uuid)
    || new Set(value.used_import_ids).size !== value.used_import_ids.length
    || value.used_import_ids.length > value.observed_calendar_days
    || (value.observed_calendar_days === 0) !== (value.used_import_ids.length === 0)
    || Object.keys(value.features).length !== 8) return false;
  for (const { key } of ACTIVITY_METRICS) {
    const mean = value.features[`activity_${key}_mean_7`];
    const count = value.features[`activity_${key}_observed_days_7`];
    if (!integer(count, 0, value.observed_calendar_days)
      || (mean === null) !== (count < 5)
      || (mean !== null && (!finite(mean) || mean < 0 || mean > 1440))) return false;
  }
  const features = value.features as ActivityFeatures;
  return value.has_complete_means === (missingMeans(features).length === 0);
}
export function validPreview(value: unknown, expected: SourceSelection): value is ActivityPreview {
  if (!record(value) || !validContext(value, expected) || !timestamp(value.cutoff)) return false;
  return value.mode === "preview_only" && value.feature_schema === "pmdata_activity_v1"
    && value.lag_days === 1
    && shiftDate(localDate(value.cutoff, expected.timezone), -1) === value.window_end;
}
export function validImport(value: unknown): value is ActivityImport {
  if (!record(value) || !uuid(value.id) || !name(value.source_name)
    || typeof value.timezone_name !== "string" || !validTimezone(value.timezone_name)
    || !integer(value.source_rows, 1, 4000) || !timestamp(value.received_at)
    || typeof value.source_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.source_sha256)) return false;
  return (value.source_kind === "synthetic_demo" && value.availability_basis === "synthetic")
    || (value.source_kind === "wearable_export"
      && (value.availability_basis === "recorded" || value.availability_basis === "import_receipt"));
}
export function validActivityForecast(
  value: unknown, expected: SourceSelection,
): value is ActivityForecast {
  if (!record(value) || !record(value.model_contract)
    || !record(value.activity_context) || !validContext(value.activity_context, expected)) return false;
  const contract = value.model_contract;
  const context = value.activity_context;
  if (contract.source_kind !== "pmdata" || contract.feature_group !== "WA"
    || !name(contract.source_name) || contract.feature_schema !== "pmdata_numeric_v1"
    || contract.target_definition !== "weight_change_from_latest_kg"
    || contract.activity_lag_days !== 1 || value.horizon_days !== 7
    || value.artifact_format_version !== 1
    || (value.model_kind !== "ridge" && value.model_kind !== "random_forest")
    || !timestamp(value.generated_at) || !calendar(value.feature_date)
    || !calendar(value.target_date) || shiftDate(value.feature_date, 7) !== value.target_date
    || localDate(value.generated_at, expected.timezone) !== value.feature_date
    || shiftDate(value.feature_date, -1) !== context.window_end
    || !integer(value.observed_weight_days_14, 5, 14)
    || !integer(value.latest_weight_age_days, 0, 7)
    || !finite(value.predicted_weight_kg) || value.predicted_weight_kg <= 0
    || !finite(value.persistence_weight_kg) || value.persistence_weight_kg <= 0
    || !finite(value.prediction_change_from_latest_kg)
    || !hasReadyMean(context.features as ActivityFeatures)) return false;
  const missing = missingMeans(context.features as ActivityFeatures);
  if (!Array.isArray(context.missing_activity_mean_features)
    || context.missing_activity_mean_features.length !== missing.length
    || new Set(context.missing_activity_mean_features).size !== missing.length
    || !context.missing_activity_mean_features.every((key: unknown) =>
      typeof key === "string" && missing.includes(key))) return false;
  return Math.abs(value.predicted_weight_kg
    - value.persistence_weight_kg - value.prediction_change_from_latest_kg) < 1e-7;
}

export async function activityError(response: Response, action: "import" | "preview" | "forecast") {
  const payload: unknown = await response.json().catch(() => null);
  const detail = record(payload) ? payload.detail : null;
  const code = record(detail) ? detail.code : null;
  if (code === "research_weight_history_required")
    return "Для прогнозу потрібно 5 днів із вагою за останні 14 днів. Останнє вимірювання має бути не старше за 7 днів.";
  if (code === "research_activity_history_required")
    return "Для цього джерела й часового поясу профілю немає середнього хоча б за 5 днів. Оновіть перевірку даних.";
  if (code === "research_snapshot_changed_retry")
    return "Записи ваги змінилися під час розрахунку. Спробуйте ще раз.";
  if (code === "research_activity_model_not_configured")
    return "Модель «вага + активність» ще не налаштована на сервері.";
  if (code === "unsupported_forecast_horizon")
    return "Налаштована модель не підтримує прогноз на 7 днів.";
  if (action === "import" && response.status === 409)
    return "Щонайменше одна дата вже імпортована. Файл не додано повторно. Перевірте дані джерела; наявні дати не перезаписуються.";
  if (action === "import" && response.status === 413)
    return "Файл завеликий. Оберіть файл .csv розміром до 2 МіБ.";
  if (action === "import" && response.status === 422)
    return "Файл не відповідає формату. Перевірте колонки, джерело, часовий пояс, дати й час доступності. Файл не імпортовано.";
  if (action === "preview" && response.status === 422)
    return "Перевірте точну назву джерела та часовий пояс.";
  if (response.status === 503)
    return action === "forecast"
      ? "Модель або вхідні дані тимчасово недоступні. Перевірте налаштування сервера."
      : "Не вдалося підготувати активність. Перевірте джерело даних.";
  if (action === "import")
    return "Не вдалося підтвердити імпорт. Він міг завершитися: перевірте дані джерела перед повторним завантаженням.";
  return "Не вдалося виконати дію. Спробуйте ще раз.";
}

export function dateLabel(value: string) {
  return new Date(value + "T00:00:00Z").toLocaleDateString("uk-UA", {
    timeZone: "UTC", day: "numeric", month: "long",
  });
}
export function decimal(value: number, digits = 1, signed = false) {
  return value.toLocaleString("uk-UA", {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
    signDisplay: signed ? "exceptZero" : "auto",
  });
}
export function demoActivityCSV(timezone: string, now = new Date()): string {
  const instant = now.toISOString();
  const origin = localDate(instant, timezone);
  const header = ["date", ...ACTIVITY_METRICS.map(({ key }) => key),
    "available_at", "source_kind", "source_name", "availability_basis"].join(",");
  const rows = Array.from({ length: 8 }, (_, index) => {
    const offset = 8 - index;
    return [shiftDate(origin, -offset), offset === 3 ? "" : 180 + offset,
      offset === 4 ? 0 : 20 + offset, 0, 600 + offset, instant,
      "synthetic_demo", "activity_demo_v1", "synthetic"].join(",");
  });
  return [header, ...rows].join("\r\n") + "\r\n";
}
export function downloadCSV(content: string, filename: string) {
  const url = URL.createObjectURL(new Blob([content], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url; link.download = filename;
  document.body.append(link); link.click(); link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
