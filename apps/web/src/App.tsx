import { useCallback, useEffect, useRef, useState } from "react";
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
import SupportLibrary from "./SupportLibrary";
import Brand from "./Brand";
import Icon from "./Icon";
import Overview from "./Overview";
import ScienceGuide from "./ScienceGuide";
import editorial from "./assets/field-notes.png";

const headings: Record<DashboardSection, string> = {
  overview: "Ваш огляд",
  weight: "Історія ваги",
  daily: "Щоденник",
  forecast: "Прогноз ваги",
  profile: "Мій профіль",
  science: "Як це працює",
};
export default function App() {
  const [libraryOpen, setLibraryOpen] = useState(false);
  const libraryButton = useRef<HTMLButtonElement>(null);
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
  const [activeSection, setActiveSection] = useState<DashboardSection>("overview");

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
    window.requestAnimationFrame(() => { document.getElementById(`dashboard-panel-${section}`)?.focus({ preventScroll: true }); window.scrollTo({ top: 0, behavior: "instant" }); });
  }, []);

  const [publicInfo, setPublicInfo] = useState(false);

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
      setActiveSection("overview");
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
    setLibraryOpen(false);
    endSession();
    setActiveSection("overview");
    setPassword("");
    setError("");
    setRegistering(false);
    setRegistrationNotice("");
  }

  const handleSessionExpired = useCallback(() => {
    setSupportSource(null);
    setLibraryOpen(false);
    endSession();
    setActiveSection("overview");
    setPassword("");
    setError("Сесія завершилася. Увійдіть знову.");
  }, [endSession]);

  const token = session?.token;
  const [access, setAccess] = useState<{ token: string; kind: "user" | "admin" | "error" } | null>(null);
  const [accessAttempt, setAccessAttempt] = useState(0);
  const currentAccess = access?.token === token ? access?.kind : undefined;
  useEffect(() => {
    if (!token) return;
    const controller = new AbortController();
    let mounted = true;
    const timeout = window.setTimeout(() => controller.abort(), 10000);
    void (async () => {
      try {
        const response = await fetch("/api/v1/admin/access", {
          headers: { Authorization: `Bearer ${token}` }, cache: "no-store", signal: controller.signal,
        });
        if (!mounted) return;
        if (response.status === 401) { handleSessionExpired(); return; }
        if (!response.ok) throw new Error("Access check failed");
        const result: unknown = await response.json();
        if (typeof result !== "object" || result === null || !("is_admin" in result)
          || typeof result.is_admin !== "boolean") throw new Error("Invalid access response");
        if (!mounted) return;
        setAccess({ token, kind: result.is_admin ? "admin" : "user" });
        if (result.is_admin) window.location.replace("/admin/index.html");
      } catch {
        if (mounted) setAccess({ token, kind: "error" });
      } finally { window.clearTimeout(timeout); }
    })();
    return () => { mounted = false; controller.abort(); window.clearTimeout(timeout); };
  }, [token, accessAttempt, handleSessionExpired]);

  if (session && !restoring && !restoreError && currentAccess !== "user") {
    return <main className="page auth-page auth-access">
      <header className="auth-masthead"><Brand /></header>
      <section className="auth-form-card auth-access-card">
        <h1>{currentAccess === "error" ? "Не вдалося перевірити доступ" : "Відкриваємо ваш розділ"}</h1>
        {currentAccess === "error" ? <>
          <p role="alert">Перевірте, чи працює сервер, і спробуйте ще раз.</p>
          <div className="auth-access-actions">
            <button type="button" onClick={() => { setAccess(null); setAccessAttempt((value) => value + 1); }}>Повторити</button>
            <button type="button" className="text-button" onClick={handleLogout}>Вийти</button>
          </div>
        </> : <p role="status">{currentAccess === "admin" ? "Переходимо до адміністрування…" : "Перевіряємо доступ…"}</p>}
      </section>
    </main>;
  }

  const profile = session?.user.profile;
  const supportKey = `${session?.user.id}:${session?.token}:${forecastRevision}:${profile?.timezone ?? "UTC"}:${supportSource?.source_kind ?? ""}:${supportSource?.source_name ?? ""}`;
  return <main className={session && !restoring && !restoreError ? "page dashboard-page" : `page auth-page${registering ? " auth-register" : ""}`}>
    {session && !restoring && !restoreError ? <>
      <aside className="app-sidebar">
        <Brand compact />

        <DashboardNavigation selected={activeSection} onSelect={(section) => { setActiveSection(section); window.scrollTo({ top: 0, behavior: "instant" }); }} />
        <button ref={libraryButton} type="button" className="sidebar-library" onClick={() => setLibraryOpen(true)}><Icon name="sprout" />Картки підтримки</button>
        <div className="sidebar-bottom">
          <button className="sidebar-logout" type="button" onClick={handleLogout}><Icon name="logout" />Вийти з кабінету</button>
        </div>
      </aside>
      {libraryOpen && <SupportLibrary onClose={() => { setLibraryOpen(false); window.requestAnimationFrame(() => libraryButton.current?.focus({ preventScroll: true })); }} />}
      <div className="workspace" data-section={activeSection}>
        <header className="workspace-topbar"><button type="button" className="account-link" onClick={() => navigateFromSupport("profile")}><span className="account-avatar">{(profile?.display_name || session.user.email).slice(0, 1).toUpperCase()}</span>{profile?.display_name || "Мій профіль"}</button></header>
        <div className="workspace-content">
          <header className="workspace-heading"><div><h1 id="screen-title" tabIndex={-1}>{headings[activeSection]}</h1>
            <p className="workspace-lead">{activeSection === "overview" ? `Вітаємо${profile?.display_name ? ", " + profile.display_name : ""}.` : activeSection === "weight" ? "Тут можна додати або виправити вимірювання." : activeSection === "daily" ? "Записуйте те, що хочете пам’ятати про свій день." : activeSection === "forecast" ? "Оцінка ваги через 7 днів." : activeSection === "profile" ? "Ім’я, часовий пояс і налаштування підтримки." : "Які дані використовує прогноз і як читати результат."}</p>
          </div>{activeSection === "overview" && <button type="button" onClick={() => { setActiveSection("weight"); window.requestAnimationFrame(() => document.getElementById("weight")?.focus()); }}><Icon name="plus" />Додати вагу</button>}</header>
          <div id="dashboard-panel-overview" className="dashboard-panel" role="tabpanel" aria-labelledby="dashboard-tab-overview" hidden={activeSection !== "overview"} tabIndex={0}>
            {activeSection === "overview" && <Overview key={`${session.user.id}:${forecastRevision}`} token={session.token} timezone={profile?.timezone ?? "UTC"} onSessionExpired={handleSessionExpired} onNavigate={navigateFromSupport} />}
            {activeSection === "overview" && <SupportCard key={supportKey + ":overview"} token={session.token} source={supportSource} placement="overview" onSessionExpired={handleSessionExpired} onNavigate={navigateFromSupport} />}
          </div>
          <div id="dashboard-panel-weight" className="dashboard-panel" role="tabpanel" aria-labelledby="dashboard-tab-weight" hidden={activeSection !== "weight"} tabIndex={0}>
            <WeightHistory key={session.user.id} token={session.token} onSessionExpired={handleSessionExpired} onMeasurementSaved={invalidateForecast} />
          </div>
          <div id="dashboard-panel-daily" className="dashboard-panel" role="tabpanel" aria-labelledby="dashboard-tab-daily" hidden={activeSection !== "daily"} tabIndex={0}>
            <DailyHealthRecords key={session.user.id} token={session.token} timezone={profile?.timezone ?? "UTC"} onSessionExpired={handleSessionExpired} onRecordSaved={invalidateForecast} />
          </div>
          <div id="dashboard-panel-forecast" className="dashboard-panel" role="tabpanel" aria-labelledby="dashboard-tab-forecast" hidden={activeSection !== "forecast"} tabIndex={0}>
            <WeightForecast key={`${session.user.id}:${forecastRevision}`} token={session.token} timezoneName={profile?.timezone ?? "UTC"} onSessionExpired={handleSessionExpired} onActivityContext={handleActivityContext} />
          </div>
          <div id="dashboard-panel-profile" className="dashboard-panel" role="tabpanel" aria-labelledby="dashboard-tab-profile" hidden={activeSection !== "profile"} tabIndex={0}>
            <div className="profile-identity"><span className="identity-initial">{(profile?.display_name || session.user.email).slice(0, 1).toUpperCase()}</span><div><h2>{profile?.display_name || "Ваш обліковий запис"}</h2><p>{session.user.email}</p></div><span className="profile-zone">{profile?.timezone ?? "UTC"}</span></div>
            <ProfileEditor key={session.user.id} token={session.token} profile={profile ?? null} onSessionExpired={handleSessionExpired} onProfileSaved={(updated) => { updateProfile(session.user.id, updated); invalidateForecast(); }} />
            <p className="profile-use-note"><Icon name="science" />Часовий пояс визначає, до якого дня належать вимірювання. Ім’я та інші особисті відомості не входять до розрахунку. <button type="button" className="text-button" onClick={() => navigateFromSupport("science")}>Докладніше</button></p>
            {activeSection === "profile" && <SupportCard key={supportKey + ":profile"} token={session.token} source={supportSource} placement="settings" onSessionExpired={handleSessionExpired} onNavigate={navigateFromSupport} />}
          </div>
          <div id="dashboard-panel-science" className="dashboard-panel" role="tabpanel" aria-labelledby="dashboard-tab-science" hidden={activeSection !== "science"} tabIndex={0}><ScienceGuide /></div>
          <footer className="workspace-footer"><span>Weight Dynamics</span><span>Дослідницький прототип · Не є медичною консультацією</span></footer>
        </div>
      </div>
    </> : <>
      <header className="auth-masthead"><Brand /><nav className="auth-header-actions" aria-label="Вхід і довідка">
        <button type="button" className="text-button" disabled={busy || registering} onClick={() => setPublicInfo((value) => !value)}>{publicInfo ? "Повернутися до входу" : "Як це працює"}<Icon name="arrow" /></button>
        <a className="auth-admin-link" href="/admin/index.html"><Icon name="profile" />Вхід адміністратора</a>
      </nav></header>
      {publicInfo ? <section className="public-guide"><h1>Як це працює</h1><ScienceGuide /></section> : <div className="auth-layout">
        <div className="auth-story">
          <div className="auth-story-copy">
            <h2>Динаміка<br /><em>вашої ваги</em></h2>
            <p>Записуйте вимірювання й дивіться, як змінюється вага з часом.</p>
          </div>
          <div className="auth-art">
            <figure className="auth-print"><img src={editorial} width={1122} height={1402} alt="" /></figure>
          </div>
        </div>
        <section className="auth-form-card" aria-labelledby="screen-title">
          {restoring || restoreError ? <><h1 id="screen-title">{restoring ? "Повертаємо вас до кабінету…" : "Перевіримо з’єднання"}</h1>{restoring ? <p role="status">Відновлюємо сесію.</p> : <><p className="error" role="alert">{restoreError}</p><button type="button" onClick={retryRestore}>Спробувати ще раз</button><button type="button" className="text-button" onClick={handleLogout}>Повернутися до входу</button></>}</> : registering ? <RegisterForm onRegistered={(registeredEmail) => { setEmail(registeredEmail); setPassword(""); setError(""); setRegistering(false); setRegistrationNotice("Обліковий запис створено. Увійдіть зі своєю поштою та паролем."); window.requestAnimationFrame(() => document.getElementById("password")?.focus({ preventScroll: true })); }} onCancel={() => { setRegistering(false); setPassword(""); setError(""); window.requestAnimationFrame(() => document.getElementById("screen-title")?.focus({ preventScroll: true })); }} /> : <>
            <h1 id="screen-title" tabIndex={-1}>Вхід до кабінету</h1>
            {registrationNotice && <p className="success" role="status">{registrationNotice}</p>}
            <form onSubmit={handleLogin} aria-busy={busy}><label htmlFor="email">Електронна пошта</label><input id="email" name="email" type="email" autoComplete="username" value={email} onChange={(event) => setEmail(event.target.value)} disabled={busy} required />
              <label htmlFor="password">Пароль</label><input id="password" name="password" type="password" autoComplete="current-password" value={password} onChange={(event) => setPassword(event.target.value)} disabled={busy} required />
              {(error || (!registrationNotice && sessionNotice)) && <p className="error" role="alert">{error || sessionNotice}</p>}
              <button type="submit" disabled={busy}>{busy ? "Входимо…" : "Увійти до кабінету"}<Icon name="arrow" /></button>
            </form><div className="auth-switch"><p>Вперше тут?</p><button type="button" className="text-button" disabled={busy} onClick={() => { setPassword(""); setError(""); setRegistrationNotice(""); setRegistering(true); }}>Створити обліковий запис <Icon name="arrow" /></button></div>
          </>}
        </section>
      </div>}
      <footer className="auth-footer"><span>Weight Dynamics</span><span>Дослідницький прототип · Не є медичною консультацією</span></footer>
    </>}
  </main>;
}
