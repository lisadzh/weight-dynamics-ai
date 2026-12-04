import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

type Measurement = {
  id: string;
  measured_at: string;
  weight_kg: string;
  note: string | null;
};

type Props = {
  measurement: Measurement;
  token: string;
  onSaved: () => void;
  onCancel: () => void;
  onSessionExpired: () => void;
};

function toLocalDateTime(value: string) {
  const date = new Date(value);
  const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
  return local.toISOString().slice(0, 16);
}

export default function WeightMeasurementEditor({
  measurement,
  token,
  onSaved,
  onCancel,
  onSessionExpired,
}: Props) {
  const [measuredAt, setMeasuredAt] = useState(() =>
    toLocalDateTime(measurement.measured_at),
  );
  const [weight, setWeight] = useState(measurement.weight_kg);
  const [note, setNote] = useState(measurement.note ?? "");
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

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;

    setError("");

    const normalizedWeight = weight.trim().replace(",", ".");
    const numericWeight = Number(normalizedWeight);
    const date = new Date(measuredAt);

    if (
      !/^\d+(\.\d{1,2})?$/.test(normalizedWeight) ||
      !Number.isFinite(numericWeight) ||
      numericWeight < 20 ||
      numericWeight > 500
    ) {
      setError("Вкажіть вагу від 20 до 500 кг, до двох знаків після коми.");
      return;
    }

    if (
      !Number.isFinite(date.getTime()) ||
      date.getTime() > Date.now() + 5 * 60000
    ) {
      setError("Вкажіть коректний час вимірювання, не в майбутньому.");
      return;
    }

    // Keep the original seconds when the displayed date/time was not changed.
    const body: {
      weight_kg: string;
      note: string | null;
      measured_at?: string;
    } = {
      weight_kg: normalizedWeight,
      note: note.trim() || null,
    };

    if (measuredAt !== toLocalDateTime(measurement.measured_at)) {
      body.measured_at = date.toISOString();
    }

    setBusy(true);
    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 15000);

    try {
      const response = await fetch(
        `/api/v1/weight-measurements/${measurement.id}`,
        {
          method: "PATCH",
          headers: {
            Authorization: `Bearer ${token}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(body),
          signal: controller.signal,
        },
      );

      if (!mounted.current) return;

      if (response.status === 401) {
        onSessionExpired();
        return;
      }

      if (response.status === 404) {
        throw new Error(
          "Цього вимірювання вже немає. Скасуйте редагування та оновіть історію.",
        );
      }

      if (response.status === 409) {
        throw new Error("Вимірювання на вибраний час уже існує.");
      }

      if (response.status === 422) {
        throw new Error("Перевірте вагу, дату та примітку.");
      }

      if (!response.ok) {
        throw new Error("Не вдалося зберегти зміни.");
      }

      onSaved();
    } catch (caught: unknown) {
      if (mounted.current) {
        setError(
          controller.signal.aborted || caught instanceof TypeError
            ? "Не вдалося отримати підтвердження. Скасуйте редагування та оновіть історію перед повторною спробою."
            : caught instanceof Error
              ? caught.message
              : "Не вдалося зберегти зміни.",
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
    <form onSubmit={handleSave} aria-busy={busy}>
      <label htmlFor="edit-measured-at">Дата й час</label>
      <input
        id="edit-measured-at"
        type="datetime-local"
        value={measuredAt}
        onChange={(event) => setMeasuredAt(event.target.value)}
        disabled={busy}
        required
      />

      <label htmlFor="edit-weight">Вага, кг</label>
      <input
        id="edit-weight"
        type="number"
        inputMode="decimal"
        min="20"
        max="500"
        step="0.01"
        value={weight}
        onChange={(event) => setWeight(event.target.value)}
        disabled={busy}
        required
      />

      <label htmlFor="edit-note">Примітка -- необов’язково</label>
      <input
        id="edit-note"
        type="text"
        maxLength={500}
        value={note}
        onChange={(event) => setNote(event.target.value)}
        disabled={busy}
      />

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      <div className="editor-actions">
        <button type="submit" disabled={busy}>
          {busy ? "Зберігаємо…" : "Зберегти зміни"}
        </button>
        <button
          type="button"
          className="secondary"
          onClick={onCancel}
          disabled={busy}
        >
          Скасувати
        </button>
      </div>
    </form>
  );
}
