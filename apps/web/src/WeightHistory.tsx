import ActionSticker from "./ActionSticker";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import WeightChart from "./WeightChart";
import MeasurementDialog from "./MeasurementDialog";
import HelpTip from "./HelpTip";
import WeightMeasurementEditor from "./WeightMeasurementEditor";
import WeightMeasurementDelete from "./WeightMeasurementDelete";
type Measurement = {
  id: string;
  measured_at: string;
  weight_kg: string;
  note: string | null;
};
type HistoryPage = {
  items: Measurement[];
  total: number;
  limit: number;
  offset: number;
};
type Props = {
  token: string;
  onSessionExpired: () => void;
  onMeasurementSaved: () => void;
};
const PAGE_SIZE = 10;
function localDateTime() {
  const now = new Date();
  const local = new Date(now.getTime() - now.getTimezoneOffset() * 60000);
  return local.toISOString().slice(0, 16);
}
export default function WeightHistory({
  token,
  onSessionExpired,
  onMeasurementSaved,
}: Props) {
  const [page, setPage] = useState(0);
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<{
    key: string;
    data: HistoryPage | null;
    error: string;
  } | null>(null);
  const [measuredAt, setMeasuredAt] = useState(localDateTime);
  const [weight, setWeight] = useState("");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState("");
  const [success, setSuccess] = useState("");
  const [editingMeasurement, setEditingMeasurement] =
    useState<Measurement | null>(null);
  const [deletingMeasurement, setDeletingMeasurement] =
    useState<Measurement | null>(null);
  const key = `${page}:${revision}`;
  const current = result?.key === key ? result : null;
  const loading = current === null;
  const browserTimezone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const historyHeadingRef = useRef<HTMLHeadingElement | null>(null);
  const actionButtonRef = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    if (editingMeasurement || deletingMeasurement) return;
    const button = actionButtonRef.current;
    if (!button) return;
    const target = button.isConnected ? button : historyHeadingRef.current;
    target?.focus({ preventScroll: true });
    target?.scrollIntoView({
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
      block: "center",
    });
    actionButtonRef.current = null;
  }, [editingMeasurement, deletingMeasurement]);
  useEffect(() => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    let active = true;
    async function loadHistory() {
      try {
        const response = await fetch(
          `/api/v1/weight-measurements?limit=${PAGE_SIZE}&offset=${page * PAGE_SIZE}`,
          {
            headers: { Authorization: `Bearer ${token}` },
            signal: controller.signal,
          },
        );
        if (!active) return;
        if (response.status === 401) {
          onSessionExpired();
          return;
        }
        if (!response.ok) {
          throw new Error("Не вдалося завантажити історію.");
        }
        const data: HistoryPage = await response.json();
        if (active) {
          setResult({ key, data, error: "" });
        }
      } catch {
        if (active) {
          setResult({
            key,
            data: null,
            error: "Не вдалося завантажити історію. Спробуйте ще раз.",
          });
        }
      } finally {
        window.clearTimeout(timeout);
      }
    }
    void loadHistory();
    return () => {
      active = false;
      controller.abort();
      window.clearTimeout(timeout);
    };
  }, [key, page, token, onSessionExpired]);
  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (saving) return;
    setFormError("");
    setSuccess("");
    const normalizedWeight = weight.trim().replace(",", ".");
    const numericWeight = Number(normalizedWeight);
    const date = new Date(measuredAt);
    if (
      !/^\d+(\.\d{1,2})?$/.test(normalizedWeight) ||
      !Number.isFinite(numericWeight) ||
      numericWeight < 20 ||
      numericWeight > 500
    ) {
      setFormError("Вкажіть вагу від 20 до 500 кг, до двох знаків після коми.");
      return;
    }
    if (
      !Number.isFinite(date.getTime()) ||
      date.getTime() > Date.now() + 5 * 60000
    ) {
      setFormError("Вкажіть коректний час вимірювання, не в майбутньому.");
      return;
    }
    setSaving(true);
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    try {
      const response = await fetch("/api/v1/weight-measurements", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          measured_at: date.toISOString(),
          weight_kg: normalizedWeight,
          note: note.trim() || null,
        }),
        signal: controller.signal,
      });
      if (response.status === 401) {
        onSessionExpired();
        return;
      }
      if (response.status === 409) {
        throw new Error("Вимірювання на цей час уже існує. Перевірте історію.");
      }
      if (response.status === 422) {
        throw new Error("Перевірте вагу, дату та примітку.");
      }
      if (!response.ok) {
        throw new Error("Не вдалося зберегти вимірювання.");
      }
      setWeight("");
      setNote("");
      setMeasuredAt(localDateTime());
      setSuccess("Вимірювання збережено.");
      setPage(0);
      setRevision((value) => value + 1);
      onMeasurementSaved();
    } catch (caught: unknown) {
      setFormError(
        controller.signal.aborted || caught instanceof TypeError
          ? "Не вдалося отримати підтвердження. Оновіть історію перед повторним збереженням."
          : caught instanceof Error
            ? caught.message
            : "Не вдалося зберегти вимірювання.",
      );
    } finally {
      window.clearTimeout(timeout);
      setSaving(false);
    }
  }
  function handleEdited() {
    setEditingMeasurement(null);
    setFormError("");
    setSuccess("Вимірювання оновлено.");
    setPage(0);
    setRevision((value) => value + 1);
    onMeasurementSaved();
  }
  function handleDeleted(alreadyMissing: boolean) {
    setDeletingMeasurement(null);
    setFormError("");
    setSuccess(
      alreadyMissing
        ? "Вимірювання вже відсутнє. Історію оновлено."
        : "Вимірювання видалено.",
    );
    if (page > 0 && current?.data?.items.length === 1) {
      setPage((value) => value - 1);
    }
    setRevision((value) => value + 1);
    onMeasurementSaved();
  }
  return (
    <section className="weight-history" aria-labelledby="weight-title">
      {success && (success === "Вимірювання збережено." || success === "Вимірювання оновлено.") && <ActionSticker key={revision} message="Ваша історія ваги оновлена. Ще один крок до розуміння своєї динаміки." />}
      <h2 id="weight-title">Історія ваги</h2>
      <div className="weight-journal-grid">
        <aside className="weight-editor-area">
          <div className="weight-editor-title"><h3>Новий запис</h3><HelpTip label="Як додати вимірювання">Додайте фактичну вагу та час вимірювання. Можна внести минулий запис. Примітка необов’язкова; відсутні вимірювання не потрібно вигадувати.</HelpTip></div>
          <p className="time-hint">Вкажіть фактичне вимірювання. Часовий пояс введення: {browserTimezone}.</p>
        <form onSubmit={handleSave} aria-busy={saving}>
          <label htmlFor="measured-at">Дата й час</label>
          <input
            id="measured-at"
            type="datetime-local"
            value={measuredAt}
            onChange={(event) => setMeasuredAt(event.target.value)}
            disabled={saving}
            required
          />
          <label htmlFor="weight">Вага, кг</label>
          <input
            id="weight"
            type="number"
            inputMode="decimal"
            min="20"
            max="500"
            step="0.01"
            placeholder="74.00"
            value={weight}
            onChange={(event) => setWeight(event.target.value)}
            disabled={saving}
            required
          />
          <label htmlFor="measurement-note">Примітка -- необов’язково</label>
          <input
            id="measurement-note"
            type="text"
            maxLength={500}
            value={note}
            onChange={(event) => setNote(event.target.value)}
            disabled={saving}
          />
          {formError && (
            <p className="error" role="alert">
              {formError}
            </p>
          )}
          {success && (
            <p className="success" role="status">
              {success}
            </p>
          )}
          <button type="submit" disabled={saving}>
            {saving ? "Зберігаємо…" : "Зберегти вимірювання"}
          </button>
        </form>
        </aside>
        <div className="weight-list-area">
      <div className="history-heading">
        <h3 ref={historyHeadingRef} tabIndex={-1}>
          Ваші вимірювання
        </h3>
        <button
          type="button"
          className="secondary compact"
          disabled={
            loading ||
            saving ||
            editingMeasurement !== null ||
            deletingMeasurement !== null
          }
          onClick={() => setRevision((value) => value + 1)}
        >
          Оновити
        </button>
      </div>
      {loading && <p role="status">Завантажуємо історію…</p>}
      {current?.error && (
        <p className="error" role="alert">
          {current.error}
        </p>
      )}
      {current?.data && (
        <>
          <WeightChart measurements={current.data.items} />
          <p className="time-hint">Усього вимірювань: {current.data.total}</p>
          {current.data.items.length === 0 ? (
            <p>На цій сторінці немає вимірювань.</p>
          ) : (
            <div className="table-scroll">
              <table>
                <caption className="visually-hidden">Вимірювання ваги</caption>
                <thead>
                  <tr>
                    <th scope="col">Дата й час</th>
                    <th scope="col">Вага, кг</th>
                    <th scope="col">Примітка</th>
                    <th scope="col">Дії</th>
                  </tr>
                </thead>
                <tbody>
                  {current.data.items.map((item) => (
                    <tr key={item.id}>
                      <td>
                        {new Date(item.measured_at).toLocaleString("uk-UA", {
                          dateStyle: "short",
                          timeStyle: "short",
                        })}
                      </td>
                      <td>{Number(item.weight_kg).toLocaleString("uk-UA", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                      <td>{item.note ?? "--"}</td>
                      <td className="measurement-actions">
                        <button
                          type="button"
                          className="secondary compact"
                          disabled={
                            saving ||
                            editingMeasurement !== null ||
                            deletingMeasurement !== null
                          }
                          aria-label={`Редагувати вимірювання ${Number(
                            item.weight_kg,
                          ).toFixed(2)} кг від ${new Date(
                            item.measured_at,
                          ).toLocaleString("uk-UA")}`}
                          onClick={(event) => {
                            actionButtonRef.current = event.currentTarget;
                            setFormError("");
                            setSuccess("");
                            setEditingMeasurement(item);
                          }}
                        >
                          Редагувати
                        </button>
                        <button
                          type="button"
                          className="secondary compact delete-action"
                          disabled={
                            saving ||
                            editingMeasurement !== null ||
                            deletingMeasurement !== null
                          }
                          aria-label={`Видалити вимірювання ${Number(
                            item.weight_kg,
                          ).toFixed(2)} кг від ${new Date(
                            item.measured_at,
                          ).toLocaleString("uk-UA")}`}
                          onClick={(event) => {
                            actionButtonRef.current = event.currentTarget;
                            setFormError("");
                            setSuccess("");
                            setDeletingMeasurement(item);
                          }}
                        >
                          Видалити
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="pagination">
            <button
              className="secondary compact"
              disabled={
                page === 0 ||
                saving ||
                editingMeasurement !== null ||
                deletingMeasurement !== null
              }
              onClick={() => setPage((value) => value - 1)}
            >
              Назад
            </button>
            <span>Сторінка {page + 1}</span>
            <button
              className="secondary compact"
              disabled={
                (page + 1) * PAGE_SIZE >= current.data.total ||
                saving ||
                editingMeasurement !== null ||
                deletingMeasurement !== null
              }
              onClick={() => setPage((value) => value + 1)}
            >
              Далі
            </button>
          </div>
        </>
      )}

        </div>
      </div>
      {editingMeasurement && <MeasurementDialog title="Редагувати вимірювання" onCancel={() => setEditingMeasurement(null)}>
        <WeightMeasurementEditor key={editingMeasurement.id} measurement={editingMeasurement} token={token}
          onSaved={handleEdited} onCancel={() => setEditingMeasurement(null)} onSessionExpired={onSessionExpired} />
      </MeasurementDialog>}
      {deletingMeasurement && <MeasurementDialog title="Підтвердити видалення" onCancel={() => setDeletingMeasurement(null)}>
        <WeightMeasurementDelete key={deletingMeasurement.id} measurement={deletingMeasurement} token={token}
          onDeleted={handleDeleted} onCancel={() => setDeletingMeasurement(null)} onSessionExpired={onSessionExpired} />
      </MeasurementDialog>}
    </section>
  );
}
