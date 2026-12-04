import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import "./DailyHealthRecords.css";
import Icon from "./Icon";
import type { IconName } from "./Icon";
import ActionSticker from "./ActionSticker";

const fields = [
  { name: "calories_kcal", label: "Енергія, ккал", max: 20000, step: 0.01 },
  { name: "protein_g", label: "Білки, г", max: 2000, step: 0.01 },
  { name: "carbohydrates_g", label: "Вуглеводи, г", max: 2000, step: 0.01 },
  { name: "fat_g", label: "Жири, г", max: 2000, step: 0.01 },
  { name: "water_ml", label: "Вода, мл", max: 20000, step: 1 },
  { name: "steps", label: "Кроки", max: 200000, step: 1 },
  { name: "active_minutes", label: "Активність, хв", max: 1440, step: 1 },
  { name: "sleep_minutes", label: "Сон, хв", max: 1440, step: 1 },
  { name: "stress_level", label: "Стрес, 1-5", max: 5, step: 1 },
] as const;
type FieldName = (typeof fields)[number]["name"];
type FormValues = Record<FieldName, string>;
type HealthRecord = Record<FieldName, string | number | null> & {
  id: string;
  record_date: string;
  note: string | null;
};
type DateRange = { from: string; to: string };
type RecordPage = { items: HealthRecord[]; total: number };
type Props = {
  token: string;
  timezone: string;
  onSessionExpired: () => void;
  onRecordSaved: () => void;
};
const metricIcons: Record<FieldName, IconName> = { calories_kcal: "food", protein_g: "protein", carbohydrates_g: "grain", fat_g: "fat", water_ml: "water", steps: "steps", active_minutes: "forecast", sleep_minutes: "sleep", stress_level: "stress" };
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

function valuesForRecord(record?: HealthRecord): FormValues {
  const result = emptyValues();
  if (record) for (const field of fields) {
    const value = record[field.name];
    result[field.name] = value === null ? "" : String(value);
  }
  return result;
}

function HealthRecordForm({ token, timezone, onSessionExpired, record, blocked = false, onSaved, onCancel, onSavingChange }: {
  token: string; timezone: string; onSessionExpired: () => void;
  record?: HealthRecord; blocked?: boolean;
  onSaved: (date: string) => void; onCancel?: () => void; onSavingChange: (saving: boolean) => void;
}) {
  const prefix = useId();
  const [recordDate, setRecordDate] = useState(() => record?.record_date ?? todayInTimezone(timezone));
  const [values, setValues] = useState<FormValues>(() => valuesForRecord(record));
  const [note, setNote] = useState(record?.note ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const savingController = useRef<AbortController | null>(null);
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  const disabled = busy || blocked;
  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true });
    return () => { savingController.current?.abort(); savingController.current = null; };
  }, []);

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (savingController.current || blocked) return;
    setError(""); setNotice("");
    const observations: Record<string, string | number | null> = {};
    let count = 0;
    for (const field of fields) {
      const raw = values[field.name].trim();
      if (raw === "") { observations[field.name] = null; continue; }
      const value = Number(raw);
      const min = field.name === "stress_level" ? 1 : 0;
      const validPrecision = field.step === 1 ? Number.isInteger(value) : /^\d+(\.\d{1,2})?$/.test(raw);
      if (!Number.isFinite(value) || value < min || value > field.max || !validPrecision) {
        setError(`Перевірте поле «${field.label}»: допустимо від ${min} до ${field.max}${field.step === 1 ? ", ціле число" : ", до двох знаків після крапки"}.`);
        return;
      }
      observations[field.name] = field.step === 1 ? value : raw;
      count += 1;
    }
    if (!count) { setError("Залиште хоча б один показник. Самої нотатки недостатньо."); return; }
    if (!recordDate || recordDate > todayInTimezone(timezone)) {
      setError("Оберіть сьогоднішню або минулу дату у вашому часовому поясі."); return;
    }
    const normalizedNote = note.trim() || null;
    const body: Record<string, string | number | null> = {};
    if (record) {
      if (recordDate !== record.record_date) body.record_date = recordDate;
      if (normalizedNote !== record.note) body.note = normalizedNote;
      for (const field of fields) {
        const before = record[field.name];
        const after = observations[field.name];
        const changed = before === null || after === null
          ? before !== after : Number(before) !== Number(after);
        if (changed) body[field.name] = after;
      }
      if (Object.keys(body).length === 0) { setNotice("Змін поки немає. Змініть показник або натисніть «Скасувати»."); return; }
    } else {
      Object.assign(body, observations, { record_date: recordDate, note: normalizedNote });
    }
    const controller = new AbortController();
    savingController.current = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    setBusy(true); onSavingChange(true);
    try {
      const response = await fetch(record
        ? `/api/v1/daily-health-records/${record.id}` : "/api/v1/daily-health-records", {
        method: record ? "PATCH" : "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify(body), signal: controller.signal,
      });
      if (savingController.current !== controller) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (response.status === 404) throw new Error("Цей запис більше не існує. Скасуйте редагування й оновіть історію.");
      if (response.status === 409) throw new Error("Запис за цю дату вже існує. Оберіть іншу дату.");
      if (response.status === 422) throw new Error("Перевірте дату та значення. У записі має залишитися хоча б один показник.");
      if (!response.ok) throw new Error("Не вдалося зберегти запис. Спробуйте ще раз.");
      if (!record) { setValues(emptyValues()); setNote(""); }
      onSaved(recordDate);
    } catch (caught: unknown) {
      if (savingController.current === controller) {
        setError(timedOut
          ? "Відповідь не надійшла вчасно. Перевірте історію перед повторним збереженням: сервер міг уже прийняти зміни."
          : requestError(caught, false));
      }
    } finally {
      window.clearTimeout(timeout);
      if (savingController.current === controller) { savingController.current = null; setBusy(false); onSavingChange(false); }
    }
  }

  return <form className={record ? "health-inline-editor" : "health-create-form"}
    onSubmit={handleSave} aria-busy={busy} aria-label={record ? "Редагування щоденного запису" : "Новий щоденний запис"}>
    {record && <h5 ref={headingRef} tabIndex={-1}>Редагування запису</h5>}
    {record && <p className="time-hint">Доповніть показники або очистіть окреме поле, щоб прибрати його значення. Зміни збережуться після натискання кнопки.</p>}
    <label htmlFor={`${prefix}-date`}>Дата запису</label>
    <input id={`${prefix}-date`} type="date" required value={recordDate}
      max={todayInTimezone(timezone)} disabled={disabled} onChange={(event) => setRecordDate(event.target.value)} />
    <p className="time-hint health-date-hint">Часовий пояс: {timezone}. На одну дату можна зберегти один запис.</p>
    {groups.map((group) => <fieldset key={group.title} disabled={disabled}>
      <legend>{group.title}</legend>
      <div className="health-fields">
        {group.fields.map((field) => <div className="health-field" key={field.name}>
          <label htmlFor={`${prefix}-${field.name}`}>{field.label}</label>
          {field.name === "stress_level" ? <select id={`${prefix}-${field.name}`} value={values[field.name]}
            onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value }))}>
            <option value="">Не вказано</option>
            {[1, 2, 3, 4, 5].map((value) => <option key={value} value={value}>{value}</option>)}
          </select> : <input id={`${prefix}-${field.name}`} type="number" min={0} max={field.max} step={field.step}
            value={values[field.name]} placeholder="Не вказано"
            onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value }))} />}
        </div>)}
      </div>
    </fieldset>)}
    <p className="time-hint">Сон і активність - у хвилинах; наприклад, 7 годин 30 хвилин сну = 450 хв. Стрес - ваша оцінка від 1 до 5.</p>
    <label htmlFor={`${prefix}-note`}>Нотатка (необов’язково)</label>
    <textarea id={`${prefix}-note`} value={note} maxLength={500} rows={3} disabled={disabled}
      onChange={(event) => setNote(event.target.value)} />
    <p className="health-counter">{note.length}/500</p>
    {error && <p className="error" role="alert">{error}</p>}
    {notice && <p className="time-hint" role="status">{notice}</p>}
    {blocked && <p className="time-hint">Спершу завершіть або скасуйте редагування чи видалення відкритого запису.</p>}
    <div className="health-editor-actions">
      <button type="submit" disabled={disabled}>{busy ? "Зберігаємо…" : record ? "Зберегти зміни" : "Зберегти запис"}</button>
      {onCancel && <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Скасувати</button>}
    </div>
  </form>;
}

function DeleteConfirmation({ record, token, onSessionExpired, onSavingChange, onDeleted, onCancel }: {
  record: HealthRecord; token: string; onSessionExpired: () => void;
  onSavingChange: (saving: boolean) => void;
  onDeleted: (alreadyMissing: boolean) => void; onCancel: () => void;
}) {
  const prefix = useId();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const controllerRef = useRef<AbortController | null>(null);
  const cancelButton = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    cancelButton.current?.focus({ preventScroll: true });
    return () => { controllerRef.current?.abort(); controllerRef.current = null; };
  }, []);

  async function handleDelete() {
    if (controllerRef.current) return;
    const controller = new AbortController();
    controllerRef.current = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    setBusy(true); setError(""); onSavingChange(true);
    try {
      const response = await fetch(`/api/v1/daily-health-records/${record.id}`, {
        method: "DELETE", headers: { Authorization: `Bearer ${token}` }, signal: controller.signal,
      });
      if (controllerRef.current !== controller) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (response.status === 404) { onDeleted(true); return; }
      if (!response.ok) throw new Error("Не вдалося видалити запис. Спробуйте ще раз.");
      onDeleted(false);
    } catch (caught: unknown) {
      if (controllerRef.current === controller) {
        setError(timedOut
          ? "Відповідь не надійшла вчасно. Скасуйте підтвердження й оновіть історію: сервер міг уже видалити запис."
          : requestError(caught, false));
      }
    } finally {
      window.clearTimeout(timeout);
      if (controllerRef.current === controller) { controllerRef.current = null; setBusy(false); onSavingChange(false); }
    }
  }
  return <section className="health-delete-confirmation" aria-labelledby={`${prefix}-title`} aria-busy={busy}>
    <h5 id={`${prefix}-title`}>Видалити запис?</h5>
    <p>Усі показники та нотатка за {formatDate(record.record_date)} будуть видалені. Цю дію неможливо скасувати.</p>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="health-editor-actions">
      <button type="button" className="danger-button" disabled={busy} onClick={() => void handleDelete()}>
        {busy ? "Видаляємо…" : "Так, видалити запис"}
      </button>
      <button ref={cancelButton} type="button" className="secondary" disabled={busy} onClick={onCancel}>Скасувати</button>
    </div>
  </section>;
}

function HistoryPage({ token, timezone, dateRange, offset, editingId, deletingId, saving, onSavingChange, onEditingChange, onDeletingChange, onSessionExpired, onPageChange, onUpdated, onDeleted }: {
  token: string; timezone: string; dateRange: DateRange; offset: number; editingId: string | null; deletingId: string | null;
  onEditingChange: (id: string | null) => void; onSessionExpired: () => void;
  onPageChange: (offset: number) => void; onUpdated: (date: string, previousDate: string) => void;
  onDeletingChange: (id: string | null) => void;
  onDeleted: (date: string, remainingTotal: number, alreadyMissing: boolean) => void;
  saving: boolean; onSavingChange: (saving: boolean) => void;
}) {
  const [data, setData] = useState<RecordPage | null>(null);
  const [error, setError] = useState("");
  const actionButtons = useRef<Map<string, HTMLButtonElement>>(new Map());
  const { from, to } = dateRange;
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    async function load() {
      try {
        const query = new URLSearchParams({ limit: String(pageSize), offset: String(offset) });
        if (from) query.set("recorded_from", from);
        if (to) query.set("recorded_to", to);
        const response = await fetch(
          `/api/v1/daily-health-records?${query.toString()}`,
          { headers: { Authorization: `Bearer ${token}` }, signal: controller.signal },
        );
        if (!active) return;
        if (response.status === 401) { onSessionExpired(); return; }
        if (!response.ok) throw new Error("Не вдалося завантажити щоденні записи.");
        const result: RecordPage = await response.json();
        if (!Array.isArray(result.items) || !Number.isInteger(result.total) || result.total < 0) {
          throw new Error("Сервер повернув некоректну історію записів.");
        }
        if (!active) return;
        if (offset > 0 && offset >= result.total) {
          onPageChange(Math.floor(Math.max(0, result.total - 1) / pageSize) * pageSize);
          return;
        }
        setData(result);
      } catch (caught: unknown) {
        if (active) setError(requestError(caught, timedOut));
      } finally { window.clearTimeout(timeout); }
    }
    void load();
    return () => { active = false; window.clearTimeout(timeout); controller.abort(); };
  }, [token, offset, from, to, onSessionExpired, onPageChange]);
  if (error) return <p className="error" role="alert">{error}</p>;
  if (!data) return <p className="time-hint" role="status">Завантажуємо записи…</p>;
  if (data.total === 0) return <p className="health-empty">{from || to
    ? "За обраний період записів немає. Змініть дати або скиньте фільтр."
    : "Щоденних записів ще немає. Додайте перший - достатньо одного показника."}</p>;
  return <>
    <div className="health-record-list">
      {data.items.map((record) => <article className={`health-record${editingId === record.id ? " health-record-editing" : ""}${deletingId === record.id ? " health-record-deleting" : ""}`} key={record.id}>
        <div className="health-record-heading">
          <h4><time dateTime={record.record_date}>{formatDate(record.record_date)}</time></h4>
          <div className="health-record-actions">
          <button type="button" className="secondary compact" aria-expanded={editingId === record.id}
            aria-label={`Редагувати запис за ${formatDate(record.record_date)}`}
            ref={(element) => { if (element) actionButtons.current.set(record.id, element); else actionButtons.current.delete(record.id); }}
            disabled={editingId !== null || deletingId !== null || saving} onClick={() => onEditingChange(record.id)}>Редагувати</button>
          <button type="button" className="secondary compact health-delete-action" aria-expanded={deletingId === record.id}
            aria-label={`Видалити запис за ${formatDate(record.record_date)}`}
            ref={(element) => { if (element) actionButtons.current.set(`${record.id}:delete`, element); else actionButtons.current.delete(`${record.id}:delete`); }}
            disabled={editingId !== null || deletingId !== null || saving}
            onClick={() => onDeletingChange(record.id)}>Видалити</button>
          </div>
        </div>
        {deletingId === record.id && <DeleteConfirmation record={record} token={token}
          onSessionExpired={onSessionExpired} onSavingChange={onSavingChange}
          onDeleted={(alreadyMissing) => onDeleted(record.record_date, Math.max(0, data.total - 1), alreadyMissing)}
          onCancel={() => {
            onDeletingChange(null);
            window.requestAnimationFrame(() => actionButtons.current.get(`${record.id}:delete`)?.focus({ preventScroll: true }));
          }} />}
        {editingId === record.id ? <HealthRecordForm record={record} token={token} timezone={timezone}
          onSessionExpired={onSessionExpired} onSavingChange={onSavingChange} onSaved={(date) => onUpdated(date, record.record_date)}
          onCancel={() => {
            onEditingChange(null);
            window.requestAnimationFrame(() => actionButtons.current.get(record.id)?.focus({ preventScroll: true }));
          }} /> : <>
          <dl className="health-observations">
            {fields.filter((field) => record[field.name] !== null).map((field) => <div className="health-metric" key={field.name}>
              <dt><Icon name={metricIcons[field.name]} />{field.label}</dt>
              <dd>{record[field.name] === null ? "Не вказано" :
                new Intl.NumberFormat("uk-UA", { maximumFractionDigits: 2 }).format(Number(record[field.name]))}</dd>
            </div>)}
          </dl>
          {fields.some((field) => record[field.name] === null) && <details className="health-missing"><summary>Не заповнено: {fields.filter((field) => record[field.name] === null).length} показників</summary><p>{fields.filter((field) => record[field.name] === null).map((field) => field.label).join(" · ")}</p></details>}
          {record.note && <p className="health-note">{record.note}</p>}
        </>}

      </article>)}
    </div>
    <nav className="health-pagination" aria-label="Сторінки щоденних записів">
      <button type="button" className="secondary compact" disabled={offset === 0 || editingId !== null || deletingId !== null || saving}
        onClick={() => onPageChange(Math.max(0, offset - pageSize))}>Назад</button>
      <span>{data.items.length ? offset + 1 : 0}-{Math.min(offset + data.items.length, data.total)} із {data.total}</span>
      <button type="button" className="secondary compact" disabled={offset + pageSize >= data.total || editingId !== null || deletingId !== null || saving}
        onClick={() => onPageChange(offset + pageSize)}>Далі</button>
    </nav>
  </>;
}

export default function DailyHealthRecords({ token, timezone, onSessionExpired, onRecordSaved }: Props) {
  const [success, setSuccess] = useState("");
  const [offset, setOffset] = useState(0);
  const [revision, setRevision] = useState(0);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const historyHeading = useRef<HTMLHeadingElement | null>(null);
  const filterPrefix = useId();
  const [draftRange, setDraftRange] = useState<DateRange>({ from: "", to: "" });
  const [appliedRange, setAppliedRange] = useState<DateRange>({ from: "", to: "" });
  const [filterError, setFilterError] = useState("");
  const filtersLocked = editingId !== null || deletingId !== null || saving;
  const pendingFilter = draftRange.from !== appliedRange.from || draftRange.to !== appliedRange.to;

  function applyFilters(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (filtersLocked) return;
    setFilterError("");
    if (draftRange.from && draftRange.to && draftRange.from > draftRange.to) {
      setFilterError("Дата «Від» не може бути пізнішою за дату «До».");
      return;
    }
    setAppliedRange({ ...draftRange });
    setOffset(0); setRevision((value) => value + 1); setSuccess("");
  }
  function resetFilters() {
    if (filtersLocked) return;
    setDraftRange({ from: "", to: "" }); setAppliedRange({ from: "", to: "" });
    setFilterError(""); setSuccess(""); setOffset(0); setRevision((value) => value + 1);
  }
  function handleSaved(date: string, edited: boolean, dateChanged = false) {
    setEditingId(null); setDeletingId(null);
    const outsidePeriod = (appliedRange.from && date < appliedRange.from) || (appliedRange.to && date > appliedRange.to);
    setSuccess(`Запис за ${formatDate(date)} ${edited ? "оновлено" : "збережено"}.${outsidePeriod ? " Запис поза обраним періодом - скиньте фільтр, щоб побачити його." : ""}`);
    if (!edited || dateChanged) setOffset(0);
    setRevision((value) => value + 1);
    onRecordSaved();
    window.requestAnimationFrame(() => historyHeading.current?.focus({ preventScroll: true }));
  }
  function handleDeleted(date: string, remainingTotal: number, alreadyMissing: boolean) {
    setDeletingId(null);
    setSuccess(alreadyMissing
      ? `Запис за ${formatDate(date)} вже відсутній. Історію буде завантажено знову.`
      : `Запис за ${formatDate(date)} видалено.`);
    const lastOffset = Math.floor(Math.max(0, remainingTotal - 1) / pageSize) * pageSize;
    setOffset((value) => Math.min(value, lastOffset));
    setRevision((value) => value + 1);
    onRecordSaved();
    window.requestAnimationFrame(() => historyHeading.current?.focus({ preventScroll: true }));
  }
  return <section className="daily-health" aria-labelledby="daily-health-title">
    <p className="eyebrow">ВАШ ДЕНЬ У ДЕТАЛЯХ</p>
    <h2 id="daily-health-title">Щоденні показники</h2>
    <p className="time-hint">Необов’язкові записи для власного спостереження. Вони зберігаються у вашому кабінеті, але не змінюють поточний прогноз. Порожні поля можна залишити незаповненими.</p>
    {success && <p className="success" role="status">{success}</p>}
    {success.startsWith("Запис за ") && (success.includes("збережено") || success.includes("оновлено")) && <ActionSticker key={revision} message="Ваш щоденник доповнено. Продовжуйте у своєму темпі." />}
    <details className="health-form-panel">
      <summary>Додати щоденний запис</summary>
      <HealthRecordForm token={token} timezone={timezone} onSessionExpired={onSessionExpired}
        blocked={editingId !== null || deletingId !== null} onSavingChange={setSaving} onSaved={(date) => handleSaved(date, false)} />
    </details>
    <div className="health-history-heading">
      <h3 ref={historyHeading} tabIndex={-1}>Історія щоденних записів</h3>
      <button type="button" className="secondary compact" disabled={editingId !== null || deletingId !== null || saving}
        onClick={() => setRevision((value) => value + 1)}>Оновити</button>
    </div>
    <details className="health-range"><summary>Фільтр за датою</summary>
    <form className="health-filters" onSubmit={applyFilters} aria-label="Фільтр щоденних записів за датою">
      <p className="health-filter-title">Оберіть період</p>
      <div className="health-filter-fields">
        <div className="health-field">
          <label htmlFor={`${filterPrefix}-from`}>Від</label>
          <input id={`${filterPrefix}-from`} type="date" min="0001-01-01" max="9999-12-31"
            value={draftRange.from} disabled={filtersLocked}
            onChange={(event) => { setDraftRange((current) => ({ ...current, from: event.target.value })); setFilterError(""); }} />
        </div>
        <div className="health-field">
          <label htmlFor={`${filterPrefix}-to`}>До</label>
          <input id={`${filterPrefix}-to`} type="date" min="0001-01-01" max="9999-12-31"
            value={draftRange.to} disabled={filtersLocked}
            onChange={(event) => { setDraftRange((current) => ({ ...current, to: event.target.value })); setFilterError(""); }} />
        </div>
      </div>
      <p className="time-hint">Обидві дати включено. Можна заповнити лише одну межу періоду.</p>
      {filterError && <p className="error" role="alert">{filterError}</p>}
      <div className="health-filter-actions">
        <button type="submit" className="compact" disabled={filtersLocked}>Застосувати</button>
        <button type="button" className="secondary compact" disabled={filtersLocked} onClick={resetFilters}>Скинути</button>
      </div>
      {pendingFilter && !filterError && <p className="health-filter-pending">Дати змінено. Натисніть «Застосувати», щоб оновити історію.</p>}
      {filtersLocked && <p className="health-filter-pending">Зміна періоду стане доступною після завершення або скасування дії із записом.</p>}
    </form></details>
    <p className="health-active-period" role="status">
      {appliedRange.from || appliedRange.to
        ? `Період: ${appliedRange.from ? formatDate(appliedRange.from) : "від початку історії"} - ${appliedRange.to ? formatDate(appliedRange.to) : "без кінцевої дати"}`
        : "Період: усі записи"}
    </p>
    <HistoryPage key={`${revision}:${offset}`} token={token} timezone={timezone} dateRange={appliedRange} offset={offset}
      editingId={editingId} deletingId={deletingId} saving={saving} onSavingChange={setSaving} onEditingChange={(id) => { setSuccess(""); setEditingId(id); }}
      onDeletingChange={(id) => { setSuccess(""); setDeletingId(id); }} onDeleted={handleDeleted}
      onSessionExpired={onSessionExpired} onPageChange={setOffset} onUpdated={(date, previousDate) => handleSaved(date, true, date !== previousDate)} />
  </section>;
}
