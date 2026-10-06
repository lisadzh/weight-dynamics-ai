import { useCallback, useEffect, useState } from "react";

export type UserProfile = {
  display_name: string | null;
  birth_date: string | null;
  height_cm: string | number | null;
  biological_sex: "female" | "male" | "other" | "prefer_not_to_say" | null;
  timezone: string;
};

export type User = {
  id: string;
  email: string;
  is_active: boolean;
  profile: UserProfile | null;
};

type Session = {
  token: string;
  user: User;
};

const TOKEN_KEY = "weight-dynamics.access-token";

function readToken(): string | null {
  try {
    return window.sessionStorage.getItem(TOKEN_KEY) || null;
  } catch {
    return null;
  }
}

function removeToken() {
  try {
    window.sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Browser storage may be unavailable.
  }
}

export function useSession() {
  const [bootstrapToken, setBootstrapToken] = useState(readToken);
  const [session, setSession] = useState<Session | null>(null);
  const [restoring, setRestoring] = useState(Boolean(bootstrapToken));
  const [restoreError, setRestoreError] = useState("");
  const [sessionNotice, setSessionNotice] = useState("");
  const [attempt, setAttempt] = useState(0);

  const endSession = useCallback(() => {
    removeToken();
    setBootstrapToken(null);
    setSession(null);
    setRestoring(false);
    setRestoreError("");
    setSessionNotice("");
  }, []);

  const startSession = useCallback((nextSession: Session) => {
    try {
      window.sessionStorage.setItem(TOKEN_KEY, nextSession.token);
    } catch {
      throw new Error(
        "Браузер не дозволяє зберегти сесію. Перевірте налаштування сховища сайту.",
      );
    }

    setBootstrapToken(null);
    setSession(nextSession);
    setRestoring(false);
    setRestoreError("");
    setSessionNotice("");
  }, []);

  const updateProfile = useCallback((userId: string, profile: UserProfile) => {
    setSession((current) => {
      if (!current || current.user.id !== userId) return current;
      return { ...current, user: { ...current.user, profile } };
    });
  }, []);

  function retryRestore() {
    setRestoreError("");
    setRestoring(true);
    setAttempt((value) => value + 1);
  }

  useEffect(() => {
    if (!bootstrapToken) return;

    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    let active = true;

    async function restore() {
      try {
        const response = await fetch("/api/v1/users/me", {
          headers: {
            Authorization: `Bearer ${bootstrapToken}`,
          },
          signal: controller.signal,
        });

        if (!active) return;

        if (response.status === 401) {
          endSession();
          setSessionNotice("Сесія завершилася. Увійдіть знову.");
          return;
        }

        if (!response.ok) {
          throw new Error("Session verification failed");
        }

        const user: User = await response.json();

        if (active) {
          setSession({ token: bootstrapToken as string, user });
          setRestoreError("");
          setRestoring(false);
        }
      } catch {
        if (active) {
          setRestoreError(
            "Не вдалося перевірити сесію. Перевірте з’єднання та спробуйте ще раз.",
          );
          setRestoring(false);
        }
      } finally {
        window.clearTimeout(timeout);
      }
    }

    void restore();

    return () => {
      active = false;
      controller.abort();
      window.clearTimeout(timeout);
    };
  }, [bootstrapToken, attempt, endSession]);

  return {
    session,
    restoring,
    restoreError,
    sessionNotice,
    startSession,
    endSession,
    updateProfile,
    retryRestore,
  };
}
