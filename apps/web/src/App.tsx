import { useCallback, useState } from "react";
import type { FormEvent } from "react";
import "./App.css";
import WeightHistory from "./WeightHistory";
import { useSession } from "./useSession";
import type { User } from "./useSession";
import WeightForecast from "./WeightForecast";
import DailyHealthRecords from "./DailyHealthRecords";
import RegisterForm from "./RegisterForm";
import ProfileEditor from "./ProfileEditor";
import DashboardNavigation from "./DashboardNavigation";
import type { DashboardSection } from "./DashboardNavigation";
import SupportCard from "./SupportCard";
import type { SupportActivitySource } from "./supportData";

export default function App() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const {
    session,
    restoring,
    restoreError,
    sessionNotice,
    startSession,
    endSession,
    updateProfile,
    retryRestore,
  } = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [forecastRevision, setForecastRevision] = useState(0);
  const [registering, setRegistering] = useState(false);
  const [registrationNotice, setRegistrationNotice] = useState("");
  const [activeSection, setActiveSection] = useState<DashboardSection>("weight");

  const [supportSource, setSupportSource] = useState<SupportActivitySource | null>(null);
  const handleActivityContext = useCallback((source: SupportActivitySource | null) => {
    setSupportSource((previous) => previous?.source_name === source?.source_name
      && previous?.source_kind === source?.source_kind ? previous : source);
  }, []);
  const invalidateForecast = useCallback(() => {
    setSupportSource(null);
    setForecastRevision((value) => value + 1);
  }, []);

  const navigateFromSupport = useCallback((section: DashboardSection) => {
    setActiveSection(section);
    window.requestAnimationFrame(() => document.getElementById(`dashboard-panel-${section}`)?.focus());
  }, []);

  async function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;

    setBusy(true);
    setError("");

    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 15000);

    try {
      const body = new URLSearchParams({
        username: email.trim().toLowerCase(),
        password,
      });

      const loginResponse = await fetch("/api/v1/auth/login", {
        method: "POST",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded",
        },
        body,
        signal: controller.signal,
      });

      if (loginResponse.status === 401) {
        throw new Error("Неправильна електронна пошта або пароль.");
      }

      if (!loginResponse.ok) {
        throw new Error("Не вдалося увійти. Спробуйте ще раз.");
      }

      const tokenData = await loginResponse.json();

      if (
        typeof tokenData.access_token !== "string" ||
        tokenData.access_token.length === 0
      ) {
        throw new Error("Не вдалося підтвердити вхід.");
      }

      const userResponse = await fetch("/api/v1/users/me", {
        headers: {
          Authorization: `Bearer ${tokenData.access_token}`,
        },
        signal: controller.signal,
      });

      if (!userResponse.ok) {
        throw new Error("Не вдалося завантажити обліковий запис.");
      }

      const user: User = await userResponse.json();

      setSupportSource(null);
      startSession({ token: tokenData.access_token, user });
      setActiveSection("weight");
      setPassword("");
      setRegistrationNotice("");
    } catch (caught: unknown) {
      if (controller.signal.aborted) {
        setError("Сервер не відповів вчасно. Спробуйте ще раз.");
      } else if (caught instanceof TypeError) {
        setError("Не вдалося з’єднатися із сервером.");
      } else {
        setError(
          caught instanceof Error
            ? caught.message
            : "Сталася помилка. Спробуйте ще раз.",
        );
      }
    } finally {
      window.clearTimeout(timeout);
      setBusy(false);
    }
  }

  function handleLogout() {
    setSupportSource(null);
    endSession();
    setActiveSection("weight");
    setPassword("");
    setError("");
    setRegistering(false);
    setRegistrationNotice("");
  }

  const handleSessionExpired = useCallback(() => {
    setSupportSource(null);
    endSession();
    setActiveSection("weight");
    setPassword("");
    setError("Сесія завершилася. Увійдіть знову.");
  }, [endSession]);

  return (
    <main className={session ? "page dashboard-page" : "page"}>
      <header className="brand">
        <span className="brand-mark" aria-hidden="true">
          W
        </span>
        <span>Weight Dynamics AI</span>
      </header>

      <section
        className={session ? "card dashboard-card" : "card"}
        aria-labelledby="screen-title"
      >
        {restoring || restoreError ? (
          <>
            <p className="eyebrow">ОСОБИСТИЙ КАБІНЕТ</p>
            <h1 id="screen-title">
              {restoring ? "Відновлюємо вхід" : "Перевіримо з’єднання"}
            </h1>

            {restoring ? (
              <p className="intro" role="status">
                Перевіряємо вашу сесію…
              </p>
            ) : (
              <>
                <p className="error" role="alert">
                  {restoreError}
                </p>
                <button
                  className="restore-retry"
                  type="button"
                  onClick={retryRestore}
                >
                  Спробувати ще раз
                </button>
                <button
                  className="secondary"
                  type="button"
                  onClick={handleLogout}
                >
                  Повернутися до входу
                </button>
              </>
            )}
          </>
        ) : session ? (
          <>
            <p className="eyebrow">ОСОБИСТИЙ КАБІНЕТ</p>
            <h1 id="screen-title">
              Вітаємо
              {session.user.profile?.display_name
                ? `, ${session.user.profile.display_name}`
                : ""}
              !
            </h1>
            <p className="intro">Переглядайте вимірювання, додавайте показники та формуйте прогноз.</p>

            <DashboardNavigation selected={activeSection} onSelect={setActiveSection} />

            <SupportCard
              key={`${session.user.id}:${session.token}:${forecastRevision}:${session.user.profile?.timezone ?? "UTC"}:${supportSource?.source_kind ?? ""}:${supportSource?.source_name ?? ""}`}
              token={session.token} source={supportSource}
              onSessionExpired={handleSessionExpired} onNavigate={navigateFromSupport}
            />

            <div id="dashboard-panel-profile" className="dashboard-panel" role="tabpanel"
              aria-labelledby="dashboard-tab-profile" hidden={activeSection !== "profile"} tabIndex={0}>
              <div className="dashboard-account">
                <h2 className="dashboard-account-title">Мій профіль</h2>
                <dl className="account">
                  <div>
                    <dt>Електронна пошта</dt>
                    <dd>{session.user.email}</dd>
                  </div>
                  <div>
                    <dt>Часовий пояс</dt>
                    <dd>{session.user.profile?.timezone ?? "Не вказано"}</dd>
                  </div>
                </dl>
              </div>

              <ProfileEditor
                key={session.user.id}
                token={session.token}
                profile={session.user.profile}
                onSessionExpired={handleSessionExpired}
                onProfileSaved={(profile) => {
                  updateProfile(session.user.id, profile);
                  invalidateForecast();
                }}
              />
            </div>

            <div id="dashboard-panel-weight" className="dashboard-panel" role="tabpanel"
              aria-labelledby="dashboard-tab-weight" hidden={activeSection !== "weight"} tabIndex={0}>
              <WeightHistory
                token={session.token}
                onSessionExpired={handleSessionExpired}
                onMeasurementSaved={invalidateForecast}
              />
            </div>

            <div id="dashboard-panel-daily" className="dashboard-panel" role="tabpanel"
              aria-labelledby="dashboard-tab-daily" hidden={activeSection !== "daily"} tabIndex={0}>
              <DailyHealthRecords
                key={session.user.id}
                token={session.token}
                timezone={session.user.profile?.timezone ?? "UTC"}
                onSessionExpired={handleSessionExpired}
                onRecordSaved={invalidateForecast}
              />
            </div>

            <div id="dashboard-panel-forecast" className="dashboard-panel" role="tabpanel"
              aria-labelledby="dashboard-tab-forecast" hidden={activeSection !== "forecast"} tabIndex={0}>
              <WeightForecast
                key={`${session.user.id}:${forecastRevision}`}
                token={session.token}
                onActivityContext={handleActivityContext}
                timezoneName={session.user.profile?.timezone ?? "UTC"}
                onSessionExpired={handleSessionExpired}
              />
            </div>

            <div className="dashboard-footer">
              <button type="button" className="secondary compact" onClick={handleLogout}>Вийти</button>
            </div>
          </>
        ) : registering ? (
          <RegisterForm
            onRegistered={(registeredEmail) => {
              setEmail(registeredEmail);
              setPassword("");
              setError("");
              setRegistering(false);
              setRegistrationNotice("Обліковий запис створено. Увійдіть зі своєю поштою та паролем.");
              window.requestAnimationFrame(() => document.getElementById("password")?.focus({ preventScroll: true }));
            }}
            onCancel={() => {
              setRegistering(false);
              setPassword("");
              setError("");
              window.requestAnimationFrame(() => document.getElementById("screen-title")?.focus({ preventScroll: true }));
            }}
          />
        ) : (
          <>
            <p className="eyebrow">ВАША ДИНАМІКА. БІЛЬШЕ РОЗУМІННЯ.</p>
            <h1 id="screen-title" className="auth-screen-title" tabIndex={-1}>Увійдіть до свого кабінету</h1>
            <p className="intro">
              Історія ваги та пояснення прогнозів — в одному місці.
            </p>

            {registrationNotice && (
              <p className="success auth-registration-notice" role="status">{registrationNotice}</p>
            )}

            <form onSubmit={handleLogin} aria-busy={busy}>
              <label htmlFor="email">Електронна пошта</label>
              <input
                id="email"
                name="email"
                type="email"
                autoComplete="username"
                placeholder="you@example.com"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                disabled={busy}
                required
              />

              <label htmlFor="password">Пароль</label>
              <input
                id="password"
                name="password"
                type="password"
                autoComplete="current-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                disabled={busy}
                required
              />

              {(error || (!registrationNotice && sessionNotice)) && (
                <p className="error" role="alert">
                  {error || sessionNotice}
                </p>
              )}

              <button type="submit" disabled={busy}>
                {busy ? "Входимо…" : "Увійти"}
              </button>
            </form>
            <div className="auth-switch">
              <p>Ще не маєте облікового запису?</p>
              <button type="button" className="secondary" disabled={busy}
                onClick={() => {
                  setPassword(""); setError(""); setRegistrationNotice(""); setRegistering(true);
                }}>
                Створити обліковий запис
              </button>
            </div>
          </>
        )}
      </section>

      <footer>Дослідницький прототип · Не є медичною консультацією</footer>
    </main>
  );
}
