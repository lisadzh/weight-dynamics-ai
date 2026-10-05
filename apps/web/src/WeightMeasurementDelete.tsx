import { useEffect, useRef, useState } from "react";

type Measurement = {
  id: string;
  measured_at: string;
  weight_kg: string;
};

type Props = {
  measurement: Measurement;
  token: string;
  onDeleted: (alreadyMissing: boolean) => void;
  onCancel: () => void;
  onSessionExpired: () => void;
};

export default function WeightMeasurementDelete({
  measurement,
  token,
  onDeleted,
  onCancel,
  onSessionExpired,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const mounted = useRef(false);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    mounted.current = true;

    return () => {
      mounted.current = false;
      request.current?.abort();
    };
  }, []);

  async function handleDelete() {
    if (busy) return;

    setBusy(true);
    setError("");

    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 15000);

    try {
      const response = await fetch(
        `/api/v1/weight-measurements/${measurement.id}`,
        {
          method: "DELETE",
          headers: {
            Authorization: `Bearer ${token}`,
          },
          signal: controller.signal,
        },
      );

      if (!mounted.current) return;

      if (response.status === 401) {
        onSessionExpired();
        return;
      }

      if (response.status === 404) {
        onDeleted(true);
        return;
      }

      if (response.status !== 204) {
        throw new Error("Не вдалося видалити вимірювання.");
      }

      onDeleted(false);
    } catch (caught: unknown) {
      if (mounted.current) {
        setError(
          controller.signal.aborted || caught instanceof TypeError
            ? "Не вдалося отримати підтвердження. Скасуйте дію та оновіть історію, щоб перевірити стан запису."
            : caught instanceof Error
              ? caught.message
              : "Не вдалося видалити вимірювання.",
        );
      }
    } finally {
      window.clearTimeout(timeout);
      request.current = null;

      if (mounted.current) {
        setBusy(false);
      }
    }
  }

  return (
    <div className="delete-confirmation" aria-busy={busy}>
      <p>
        Видалити вимірювання{" "}
        <strong>
          {Number(measurement.weight_kg).toLocaleString("uk-UA", {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2,
          })}{" "}
          кг
        </strong>{" "}
        від {new Date(measurement.measured_at).toLocaleString("uk-UA")}?
      </p>
      <p className="time-hint">
        Запис буде видалено з історії. Цю дію неможливо скасувати.
      </p>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      <div className="editor-actions">
        <button
          type="button"
          className="secondary"
          onClick={onCancel}
          disabled={busy}
        >
          Залишити запис
        </button>
        <button
          type="button"
          className="danger-button"
          onClick={handleDelete}
          disabled={busy}
        >
          {busy ? "Видаляємо…" : "Так, видалити"}
        </button>
      </div>
    </div>
  );
}
