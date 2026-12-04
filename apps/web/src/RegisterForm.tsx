import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import "./RegisterForm.css";

type Props = {
  onRegistered: (email: string) => void;
  onCancel: () => void;
};
function browserTimezone(): string {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
}
function validationMessage(payload: unknown): string {
  const fallback = "Перевірте введені дані. Сервер не прийняв реєстрацію.";
  if (!payload || typeof payload !== "object" || !("detail" in payload) || !Array.isArray(payload.detail)) return fallback;
  for (const issue of payload.detail) {
    if (!issue || typeof issue !== "object" || !("loc" in issue) || !Array.isArray(issue.loc)) continue;
    if (issue.loc.includes("email")) return "Перевірте адресу електронної пошти.";
    if (issue.loc.includes("password")) return "Пароль має містити від 12 до 128 символів і не складатися лише з пробілів.";
    if (issue.loc.includes("display_name")) return "Ім’я має містити від 1 до 100 символів або бути порожнім.";
    if (issue.loc.includes("timezone")) return "Сервер не прийняв часовий пояс. Перевірте налаштування часу у браузері.";
  }
  return fallback;
}

export default function RegisterForm({ onRegistered, onCancel }: Props) {
  const prefix = useId();
  const [email, setEmail] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [timezone] = useState(browserTimezone);
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const controllerRef = useRef<AbortController | null>(null);
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true });
    return () => { controllerRef.current?.abort(); controllerRef.current = null; };
  }, []);

  async function handleRegister(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (controllerRef.current) return;
    setError("");
    const normalizedEmail = email.trim().toLowerCase();
    const name = displayName.trim();
    const length = Array.from(password).length;
    if (!normalizedEmail) { setError("Вкажіть електронну пошту."); return; }
    if (length < 12 || length > 128 || !password.trim()) {
      setError("Пароль має містити від 12 до 128 символів і не складатися лише з пробілів."); return;
    }
    if (password !== confirmation) { setError("Паролі не збігаються. Перевірте підтвердження."); return; }
    if (Array.from(name).length > 100) { setError("Ім’я має містити не більше 100 символів."); return; }
    const controller = new AbortController();
    controllerRef.current = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 15000);
    setBusy(true);
    try {
      const response = await fetch("/api/v1/auth/register", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
        body: JSON.stringify({
          email: normalizedEmail,
          password,
          profile: { timezone, ...(name ? { display_name: name } : {}) },
        }),
      });
      if (controllerRef.current !== controller) return;
      if (response.status === 409) throw new Error("Ця електронна пошта вже зареєстрована. Поверніться до входу або використайте іншу адресу.");
      if (response.status === 422) {
        const payload: unknown = await response.json().catch(() => null);
        if (controllerRef.current !== controller) return;
        throw new Error(validationMessage(payload));
      }
      if (!response.ok) throw new Error("Не вдалося створити обліковий запис. Спробуйте ще раз.");
      setPassword(""); setConfirmation("");
      onRegistered(normalizedEmail);
    } catch (caught: unknown) {
      if (controllerRef.current !== controller) return;
      if (timedOut) {
        setError("Відповідь не надійшла вчасно. Обліковий запис міг бути створений - спробуйте увійти з цією поштою та паролем.");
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

  return <>
    <p className="eyebrow">ПОЧНІТЬ ВЛАСНУ ІСТОРІЮ</p>
    <h1 id="screen-title" className="auth-screen-title" ref={headingRef} tabIndex={-1}>Створіть обліковий запис</h1>
    <p className="intro">Збережіть свою історію ваги. Особистий профіль і підтримку можна налаштувати після входу.</p>
    <form className="register-form" onSubmit={handleRegister} aria-busy={busy}>
      <div className="register-fields"><div className="register-field">
      <label htmlFor={`${prefix}-name`}>Як до вас звертатися <span className="register-optional">(необов’язково)</span></label>
      <input id={`${prefix}-name`} name="display_name" type="text" autoComplete="nickname" maxLength={100}
        value={displayName} disabled={busy} placeholder="Ваше ім’я" onChange={(event) => setDisplayName(event.target.value)} />
      </div><div className="register-field">
      <label htmlFor={`${prefix}-email`}>Електронна пошта</label>
      <input id={`${prefix}-email`} name="email" type="email" autoComplete="username" autoCapitalize="none" spellCheck={false}
        value={email} disabled={busy} placeholder="you@example.com" required onChange={(event) => setEmail(event.target.value)} />
      </div><div className="register-field">
      <label htmlFor={`${prefix}-password`}>Пароль</label>
      <input id={`${prefix}-password`} name="password" type={showPassword ? "text" : "password"} autoComplete="new-password"
        value={password} disabled={busy} minLength={12} maxLength={128} required aria-describedby={`${prefix}-password-hint`}
        onChange={(event) => setPassword(event.target.value)} />
      <p className="register-hint" id={`${prefix}-password-hint`}>Від 12 до 128 символів. Пароль не може складатися лише з пробілів.</p>
      </div><div className="register-field">
      <label htmlFor={`${prefix}-confirmation`}>Повторіть пароль</label>
      <input id={`${prefix}-confirmation`} name="password_confirmation" type={showPassword ? "text" : "password"}
        autoComplete="new-password" value={confirmation} disabled={busy} minLength={12} maxLength={128} required
        onChange={(event) => setConfirmation(event.target.value)} />
      </div></div>
      <label className="register-show-password" htmlFor={`${prefix}-show`}>
        <input id={`${prefix}-show`} type="checkbox" checked={showPassword} disabled={busy}
          onChange={(event) => setShowPassword(event.target.checked)} />
        Показати паролі
      </label>
      <p className="register-timezone">Часовий пояс: <strong>{timezone}</strong><br />Визначено за налаштуваннями вашого браузера.</p>
      {error && <p className="error" role="alert">{error}</p>}
      <button type="submit" disabled={busy}>{busy ? "Створюємо обліковий запис…" : "Створити обліковий запис"}</button>
    </form>
    <div className="auth-switch">
      <p>Уже маєте обліковий запис?</p>
      <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Повернутися до входу</button>
    </div>
  </>;
}
