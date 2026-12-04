import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { UserProfile } from "./useSession";
import "./ProfileEditor.css";

type Props = {
  token: string;
  profile: UserProfile | null;
  onSessionExpired: () => void;
  onProfileSaved: (profile: UserProfile) => void;
};
const timezoneSuggestions = ["UTC", "Europe/Berlin", "Europe/Kyiv", "Europe/Warsaw", "Europe/London", "America/New_York", "Asia/Tokyo"];
function localToday(): string {
  const date = new Date();
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
}
function displayDate(value: string): string {
  return new Intl.DateTimeFormat("uk-UA", { dateStyle: "long", timeZone: "UTC" })
    .format(new Date(`${value}T00:00:00Z`));
}
function profileValidationMessage(payload: unknown): string {
  const fallback = "Перевірте дані профілю. Сервер не прийняв зміни.";
  if (!payload || typeof payload !== "object" || !("detail" in payload) || !Array.isArray(payload.detail)) return fallback;
  for (const issue of payload.detail) {
    if (!issue || typeof issue !== "object" || !("loc" in issue) || !Array.isArray(issue.loc)) continue;
    if (issue.loc.includes("timezone")) return "Невідомий часовий пояс. Вкажіть назву, наприклад Europe/Berlin.";
    if (issue.loc.includes("birth_date")) return "Перевірте дату народження: вона не може бути в майбутньому.";
    if (issue.loc.includes("height_cm")) return "Зріст має бути від 80 до 250 см, до двох знаків після крапки.";
    if (issue.loc.includes("display_name")) return "Ім’я має містити до 100 символів або бути порожнім.";
  }
  return fallback;
}

function ProfileForm({ token, profile, onSessionExpired, onProfileSaved, onCancel }: Props & { onCancel: () => void }) {
  const prefix = useId();
  const [name, setName] = useState(profile?.display_name ?? "");
  const [birthDate, setBirthDate] = useState(profile?.birth_date ?? "");
  const [height, setHeight] = useState(profile?.height_cm == null ? "" : String(profile.height_cm));
  const [sex, setSex] = useState<UserProfile["biological_sex"]>(profile?.biological_sex ?? null);
  const [timezone, setTimezone] = useState(profile?.timezone ?? "UTC");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const controllerRef = useRef<AbortController | null>(null);
  const heading = useRef<HTMLHeadingElement | null>(null);
  useEffect(() => {
    heading.current?.focus({ preventScroll: true });
    return () => { controllerRef.current?.abort(); controllerRef.current = null; };
  }, []);

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (controllerRef.current) return;
    setError(""); setNotice("");
    const displayName = name.trim() || null;
    const normalizedTimezone = timezone.trim();
    const heightValue = height.trim();
    if (displayName && Array.from(displayName).length > 100) { setError("Ім’я має містити не більше 100 символів."); return; }
    if (birthDate && birthDate > localToday()) { setError("Дата народження не може бути в майбутньому."); return; }
    if (heightValue && (!/^\d+(\.\d{1,2})?$/.test(heightValue) || Number(heightValue) < 80 || Number(heightValue) > 250)) {
      setError("Зріст має бути від 80 до 250 см, до двох знаків після крапки."); return;
    }
    if (!normalizedTimezone || /^[+-]/.test(normalizedTimezone)) {
      setError("Вкажіть часовий пояс, наприклад Europe/Berlin."); return;
    }
    try { new Intl.DateTimeFormat("uk-UA", { timeZone: normalizedTimezone }).format(); }
    catch { setError("Невідомий часовий пояс. Вкажіть назву, наприклад Europe/Berlin."); return; }
    const body: Record<string, string | null> = {};
    if (displayName !== (profile?.display_name ?? null)) body.display_name = displayName;
    if ((birthDate || null) !== (profile?.birth_date ?? null)) body.birth_date = birthDate || null;
    if (sex !== (profile?.biological_sex ?? null)) body.biological_sex = sex;
    const beforeHeight = profile?.height_cm ?? null;
    const afterHeight = heightValue || null;
    if (beforeHeight === null || afterHeight === null ? beforeHeight !== afterHeight : Number(beforeHeight) !== Number(afterHeight)) {
      body.height_cm = afterHeight;
    }
    if (!profile || normalizedTimezone !== profile.timezone) body.timezone = normalizedTimezone;
    if (!Object.keys(body).length) { setNotice("Змін поки немає. Змініть поле або натисніть «Скасувати»."); return; }
    const controller = new AbortController();
    controllerRef.current = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    setBusy(true);
    try {
      const response = await fetch("/api/v1/users/me/profile", {
        method: "PATCH", headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify(body), signal: controller.signal,
      });
      if (controllerRef.current !== controller) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (response.status === 404) { onSessionExpired(); return; }
      if (response.status === 422) {
        const payload: unknown = await response.json().catch(() => null);
        if (controllerRef.current !== controller) return;
        throw new Error(profileValidationMessage(payload));
      }
      if (!response.ok) throw new Error("Не вдалося зберегти профіль. Спробуйте ще раз.");
      const updated: UserProfile = await response.json();
      if (controllerRef.current !== controller) return;
      if (!updated || typeof updated.timezone !== "string" ||
        (updated.display_name !== null && typeof updated.display_name !== "string")) {
        throw new Error("Не вдалося отримати оновлений профіль. Оновіть сторінку, щоб перевірити збережені дані.");
      }
      onProfileSaved(updated);
    } catch (caught: unknown) {
      if (controllerRef.current !== controller) return;
      if (timedOut) {
        setError("Відповідь не надійшла вчасно. Зміни могли зберегтися -- перевірте профіль після оновлення сторінки.");
      } else if (caught instanceof TypeError) {
        setError("Не вдалося з’єднатися із сервером. Перевірте з’єднання й спробуйте ще раз.");
      } else {
        setError(caught instanceof Error ? caught.message : "Сталася помилка. Спробуйте ще раз.");
      }
    } finally {
      window.clearTimeout(timeout);
      if (controllerRef.current === controller) { controllerRef.current = null; setBusy(false); }
    }
  }
  return <form className="profile-edit-form" onSubmit={handleSave} aria-busy={busy}>
    <h3 ref={heading} tabIndex={-1}>Редагування профілю</h3>
    <p className="time-hint">Заповнюйте лише ті особисті дані, які хочете зберегти. Ім’я, дату народження та зріст можна залишити порожніми.</p>
    <label htmlFor={`${prefix}-name`}>Як до вас звертатися</label>
    <input id={`${prefix}-name`} type="text" autoComplete="nickname" maxLength={100} value={name}
      disabled={busy} placeholder="Ваше ім’я" onChange={(event) => setName(event.target.value)} />
    <div className="profile-field-grid">
      <div className="profile-field">
        <label htmlFor={`${prefix}-birth`}>Дата народження</label>
        <input id={`${prefix}-birth`} type="date" min="0001-01-01" max={localToday()} value={birthDate}
          disabled={busy} onChange={(event) => setBirthDate(event.target.value)} />
      </div>
      <div className="profile-field">
        <label htmlFor={`${prefix}-sex`}>Стать у профілі</label>
        <select id={`${prefix}-sex`} value={sex ?? ""} disabled={busy} onChange={(event) => setSex((event.target.value || null) as UserProfile["biological_sex"])}>
          <option value="">Не вказано</option><option value="female">Жіноча</option><option value="male">Чоловіча</option><option value="other">Інша</option><option value="prefer_not_to_say">Не хочу вказувати</option>
        </select>
      </div>
      <div className="profile-field">
        <label htmlFor={`${prefix}-height`}>Зріст, см</label>
        <input id={`${prefix}-height`} type="number" min={80} max={250} step={0.01} value={height}
          disabled={busy} placeholder="Не вказано" onChange={(event) => setHeight(event.target.value)} />
      </div>
    </div>
    <label htmlFor={`${prefix}-timezone`}>Часовий пояс</label>
    <input id={`${prefix}-timezone`} type="text" list={`${prefix}-timezones`} value={timezone} maxLength={64}
      disabled={busy} required placeholder="Europe/Berlin" spellCheck={false} autoCapitalize="none"
      aria-describedby={`${prefix}-timezone-hint`} onChange={(event) => setTimezone(event.target.value)} />
    <datalist id={`${prefix}-timezones`}>{timezoneSuggestions.map((value) => <option key={value} value={value} />)}</datalist>
    <p id={`${prefix}-timezone-hint`} className="profile-timezone-hint">Назва часового поясу, наприклад Europe/Berlin або Europe/Kyiv. Він визначає календарні дати щоденних записів і прогнозу.</p>
    {error && <p className="error" role="alert">{error}</p>}
    {notice && <p className="time-hint" role="status">{notice}</p>}
    <div className="profile-editor-actions">
      <button type="submit" disabled={busy}>{busy ? "Зберігаємо…" : "Зберегти зміни"}</button>
      <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Скасувати</button>
    </div>
  </form>;
}

export default function ProfileEditor(props: Props) {
  const prefix = useId();
  const [editing, setEditing] = useState(false);
  const [success, setSuccess] = useState("");
  const editButton = useRef<HTMLButtonElement | null>(null);
  function closeEditor() {
    setEditing(false);
    window.requestAnimationFrame(() => editButton.current?.focus({ preventScroll: true }));
  }
  return <section className="profile-section" aria-labelledby={`${prefix}-title`}>
    <div className="profile-heading">
      <h2 id={`${prefix}-title`}>Ваші налаштування</h2>
      <button ref={editButton} type="button" className="secondary compact" disabled={editing}
        aria-expanded={editing} aria-controls={`${prefix}-editor`}
        onClick={() => { setSuccess(""); setEditing(true); }}>Редагувати профіль</button>
    </div>
    <p className="profile-purpose"><strong>Ім’я</strong> використовується у кабінеті, <strong>часовий пояс</strong> визначає календарні дати записів. Дата народження, стать і зріст необов’язкові та не входять до поточних моделей.</p>
    {success && <p className="success" role="status">{success}</p>}
    {editing ? <div id={`${prefix}-editor`}>
      <ProfileForm {...props} onCancel={closeEditor} onProfileSaved={(updated) => {
        props.onProfileSaved(updated);
        setSuccess("Налаштування профілю збережено.");
        closeEditor();
      }} />
    </div> : <dl className="profile-summary">
      <div><dt>Дата народження</dt><dd>{props.profile?.birth_date ? displayDate(props.profile.birth_date) : "Не вказано"}</dd></div>
      <div><dt>Стать у профілі</dt><dd>{props.profile?.biological_sex ? ({ female: "Жіноча", male: "Чоловіча", other: "Інша", prefer_not_to_say: "Не хочу вказувати" }[props.profile.biological_sex]) : "Не вказано"}</dd></div>
      <div><dt>Зріст</dt><dd>{props.profile?.height_cm == null ? "Не вказано" : `${new Intl.NumberFormat("uk-UA", { maximumFractionDigits: 2 }).format(Number(props.profile.height_cm))} см`}</dd></div>
    </dl>}
  </section>;
}
