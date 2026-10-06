import { useCallback, useState } from "react";
import type { FormEvent } from "react";
import "./App.css";
import WeightHistory from "./WeightHistory";
import { useSession } from "./useSession";
import type { User } from "./useSession";
import WeightForecast from "./WeightForecast";
import DailyHealthRecords from "./DailyHealthRecords";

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
    retryRestore,
  } = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [forecastRevision, setForecastRevision] = useState(0);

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

      startSession({ token: tokenData.access_token, user });
      setPassword("");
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
    endSession();
    setPassword("");
    setError("");
  }

  const handleSessionExpired = useCallback(() => {
    endSession();
    setPassword("");
    setError("Сесія завершилася. Увійдіть знову.");
  }, [endSession]);

  return (
    <main className="page">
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
            <p className="intro">Ви увійшли до свого облікового запису.</p>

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

            <WeightHistory
              token={session.token}
              onSessionExpired={handleSessionExpired}
              onMeasurementSaved={() =>
                setForecastRevision((value) => value + 1)
              }
            />

            <DailyHealthRecords
              key={session.user.id}
              token={session.token}
              timezone={session.user.profile?.timezone ?? "UTC"}
              onSessionExpired={handleSessionExpired}
              onRecordSaved={() =>
                setForecastRevision((value) => value + 1)
              }
            />

            <WeightForecast
              key={`${session.user.id}:${forecastRevision}`}
              token={session.token}
              onSessionExpired={handleSessionExpired}
            />

            <button className="secondary" onClick={handleLogout}>
              Вийти
            </button>
          </>
        ) : (
          <>
            <p className="eyebrow">ВАША ДИНАМІКА. БІЛЬШЕ РОЗУМІННЯ.</p>
            <h1 id="screen-title">Увійдіть до свого кабінету</h1>
            <p className="intro">
              Історія ваги та пояснення прогнозів — в одному місці.
            </p>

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

              {(error || sessionNotice) && (
                <p className="error" role="alert">
                  {error || sessionNotice}
                </p>
              )}

              <button type="submit" disabled={busy}>
                {busy ? "Входимо…" : "Увійти"}
              </button>
            </form>
          </>
        )}
      </section>

      <footer>Дослідницький прототип · Не є медичною консультацією</footer>
    </main>
  );
}
