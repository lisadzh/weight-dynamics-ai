import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import "./DailyHealthRecords.css";

const fields = [
  { name: "calories_kcal", label: "Енергія, ккал", max: 20000, step: 0.01 },
  { name: "protein_g", label: "Білки, г", max: 2000, step: 0.01 },
  { name: "carbohydrates_g", label: "Вуглеводи, г", max: 2000, step: 0.01 },
  { name: "fat_g", label: "Жири, г", max: 2000, step: 0.01 },
  { name: "water_ml", label: "Вода, мл", max: 20000, step: 1 },
  { name: "steps", label: "Кроки", max: 200000, step: 1 },
  { name: "active_minutes", label: "Активність, хв", max: 1440, step: 1 },
  { name: "sleep_minutes", label: "Сон, хв", max: 1440, step: 1 },
  { name: "stress_level", label: "Стрес, 1–5", max: 5, step: 1 },
] as const;
type FieldName = (typeof fields)[number]["name"];
type FormValues = Record<FieldName, string>;
type HealthRecord = Record<FieldName, string | number | null> & {
  id: string;
  record_date: string;
  note: string | null;
};
type RecordPage = { items: HealthRecord[]; total: number };
type Props = {
  token: string;
  timezone: string;
  onSessionExpired: () => void;
  onRecordSaved: () => void;
};
const pageSize = 5;
const groups = [
  { title: "Харчування та вода", fields: fields.slice(0, 5) },
  { title: "Рух та відпочинок", fields: fields.slice(5) },
];
function emptyValues(): FormValues {
  return { calories_kcal: "", protein_g: "", carbohydrates_g: "", fat_g: "",
    water_ml: "", steps: "", active_minutes: "", sleep_minutes: "", stress_level: "" };
}
function todayInTimezone(timezone: string): string {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit",
  }).formatToParts(new Date());
  const part = (name: string) => parts.find((value) => value.type === name)?.value;
  return `${part("year")}-${part("month")}-${part("day")}`;
}
function formatDate(value: string): string {
  return new Intl.DateTimeFormat("uk-UA", {
    dateStyle: "long", timeZone: "UTC",
  }).format(new Date(`${value}T00:00:00Z`));
}
function requestError(caught: unknown, timedOut: boolean): string {
  if (timedOut) return "Сервер не відповів вчасно. Спробуйте ще раз.";
  if (caught instanceof TypeError) return "Не вдалося з’єднатися із сервером.";
  return caught instanceof Error ? caught.message : "Сталася помилка. Спробуйте ще раз.";
}

function HistoryPage({ token, offset, onSessionExpired, onPageChange }: {
  token: string; offset: number; onSessionExpired: () => void;
  onPageChange: (offset: number) => void;
}) {
  const [data, setData] = useState<RecordPage | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    async function load() {
      try {
        const response = await fetch(
          `/api/v1/daily-health-records?limit=${pageSize}&offset=${offset}`,
          { headers: { Authorization: `Bearer ${token}` }, signal: controller.signal },
        );
        if (!active) return;
        if (response.status === 401) { onSessionExpired(); return; }
        if (!response.ok) throw new Error("Не вдалося завантажити щоденні записи.");
        const result: RecordPage = await response.json();
        if (!Array.isArray(result.items) || !Number.isInteger(result.total) || result.total < 0) {
          throw new Error("Сервер повернув некоректну історію записів.");
        }
        if (active) setData(result);
      } catch (caught: unknown) {
        if (active) setError(requestError(caught, timedOut));
      } finally { window.clearTimeout(timeout); }
    }
    void load();
    return () => { active = false; window.clearTimeout(timeout); controller.abort(); };
  }, [token, offset, onSessionExpired]);
  if (error) return <p className="error" role="alert">{error}</p>;
  if (!data) return <p className="time-hint" role="status">Завантажуємо записи…</p>;
  if (data.total === 0) return <p className="health-empty">Щоденних записів ще немає. Додайте перший — достатньо одного показника.</p>;
  return <>
    <div className="health-record-list">
      {data.items.map((record) => <article className="health-record" key={record.id}>
        <h4><time dateTime={record.record_date}>{formatDate(record.record_date)}</time></h4>
        <dl className="health-observations">
          {fields.map((field) => <div key={field.name}>
            <dt>{field.label}</dt>
            <dd>{record[field.name] === null ? "Не вказано" :
              new Intl.NumberFormat("uk-UA", { maximumFractionDigits: 2 }).format(Number(record[field.name]))}</dd>
          </div>)}
        </dl>
        {record.note && <p className="health-note">{record.note}</p>}
      </article>)}
    </div>
    <nav className="health-pagination" aria-label="Сторінки щоденних записів">
      <button type="button" className="secondary compact" disabled={offset === 0}
        onClick={() => onPageChange(Math.max(0, offset - pageSize))}>Назад</button>
      <span>{data.items.length ? offset + 1 : 0}–{Math.min(offset + data.items.length, data.total)} із {data.total}</span>
      <button type="button" className="secondary compact" disabled={offset + pageSize >= data.total}
        onClick={() => onPageChange(offset + pageSize)}>Далі</button>
    </nav>
  </>;
}

export default function DailyHealthRecords({ token, timezone, onSessionExpired, onRecordSaved }: Props) {
  const [recordDate, setRecordDate] = useState(() => todayInTimezone(timezone));
  const [values, setValues] = useState<FormValues>(emptyValues);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [offset, setOffset] = useState(0);
  const [revision, setRevision] = useState(0);
  const savingController = useRef<AbortController | null>(null);
  useEffect(() => () => { savingController.current?.abort(); savingController.current = null; }, []);

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (savingController.current) return;
    setError(""); setSuccess("");
    const body: Record<string, string | number | null> = { record_date: recordDate, note: note.trim() || null };
    let observations = 0;
    for (const field of fields) {
      const raw = values[field.name].trim();
      if (raw === "") { body[field.name] = null; continue; }
      const value = Number(raw);
      const min = field.name === "stress_level" ? 1 : 0;
      const validPrecision = field.step === 1 ? Number.isInteger(value) : /^\d+(\.\d{1,2})?$/.test(raw);
      if (!Number.isFinite(value) || value < min || value > field.max || !validPrecision) {
        setError(`Перевірте поле «${field.label}»: допустимо від ${min} до ${field.max}${field.step === 1 ? ", ціле число" : ", до двох знаків після крапки"}.`);
        return;
      }
      body[field.name] = field.step === 1 ? value : raw;
      observations += 1;
    }
    if (!observations) { setError("Заповніть хоча б один показник. Самої нотатки недостатньо."); return; }
    if (!recordDate || recordDate > todayInTimezone(timezone)) {
      setError("Оберіть сьогоднішню або минулу дату у вашому часовому поясі."); return;
    }
    const controller = new AbortController();
    savingController.current = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    setBusy(true);
    try {
      const response = await fetch("/api/v1/daily-health-records", {
        method: "POST", headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify(body), signal: controller.signal,
      });
      if (savingController.current !== controller) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (response.status === 409) throw new Error("Запис за цю дату вже існує. Оберіть іншу дату.");
      if (response.status === 422) throw new Error("Перевірте дату та значення показників. Сервер не прийняв запис.");
      if (!response.ok) throw new Error("Не вдалося зберегти запис. Спробуйте ще раз.");
      setValues(emptyValues()); setNote("");
      setSuccess(`Запис за ${formatDate(recordDate)} збережено. Прогноз можна сформувати знову.`);
      setOffset(0); setRevision((value) => value + 1);
      onRecordSaved();
    } catch (caught: unknown) {
      if (savingController.current === controller) setError(requestError(caught, timedOut));
    } finally {
      window.clearTimeout(timeout);
      if (savingController.current === controller) { savingController.current = null; setBusy(false); }
    }
  }

  return <section className="daily-health" aria-labelledby="daily-health-title">
    <p className="eyebrow">ВАШ ДЕНЬ У ДЕТАЛЯХ</p>
    <h2 id="daily-health-title">Щоденні показники</h2>
    <p className="time-hint">Харчування, рух та відпочинок допомагають доповнити історію ваги. Вносьте лише відомі значення: порожнє поле означає «не вказано».</p>
    {success && <p className="success" role="status">{success}</p>}
    <details className="health-form-panel">
      <summary>Додати щоденний запис</summary>
      <form onSubmit={handleSave} aria-busy={busy}>
        <label htmlFor="health-date">Дата запису</label>
        <input id="health-date" type="date" required value={recordDate}
          max={todayInTimezone(timezone)} disabled={busy} onChange={(event) => setRecordDate(event.target.value)} />
        <p className="time-hint health-date-hint">Часовий пояс: {timezone}. На одну дату можна зберегти один запис.</p>
        {groups.map((group) => <fieldset key={group.title} disabled={busy}>
          <legend>{group.title}</legend>
          <div className="health-fields">
            {group.fields.map((field) => <div className="health-field" key={field.name}>
              <label htmlFor={`health-${field.name}`}>{field.label}</label>
              {field.name === "stress_level" ? <select id={`health-${field.name}`} value={values[field.name]}
                onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value }))}>
                <option value="">Не вказано</option>
                {[1, 2, 3, 4, 5].map((value) => <option key={value} value={value}>{value}</option>)}
              </select> : <input id={`health-${field.name}`} type="number" min={0} max={field.max} step={field.step}
                value={values[field.name]} placeholder="Не вказано"
                onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value }))} />}
            </div>)}
          </div>
        </fieldset>)}
        <p className="time-hint">Сон і активність — у хвилинах; наприклад, 7 годин 30 хвилин сну = 450 хв. Стрес — ваша оцінка від 1 до 5.</p>
        <label htmlFor="health-note">Нотатка (необов’язково)</label>
        <textarea id="health-note" value={note} maxLength={500} rows={3} disabled={busy}
          onChange={(event) => setNote(event.target.value)} />
        <p className="health-counter">{note.length}/500</p>
        {error && <p className="error" role="alert">{error}</p>}
        <button type="submit" disabled={busy}>{busy ? "Зберігаємо…" : "Зберегти запис"}</button>
      </form>
    </details>
    <div className="health-history-heading">
      <h3>Історія щоденних записів</h3>
      <button type="button" className="secondary compact" disabled={busy}
        onClick={() => setRevision((value) => value + 1)}>Оновити</button>
    </div>
    <HistoryPage key={`${revision}:${offset}`} token={token} offset={offset}
      onSessionExpired={onSessionExpired} onPageChange={setOffset} />
  </section>;
}
