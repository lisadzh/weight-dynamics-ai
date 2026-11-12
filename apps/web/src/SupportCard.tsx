import { useEffect, useId, useRef, useState } from "react";
import type { DashboardSection } from "./DashboardNavigation";
import { observeSupportView, supportCardURL, validSupportCard, validSupportPreferences } from "./supportData";
import type { SupportActivitySource, SupportCardData } from "./supportData";
import "./SupportCard.css";

type Props = {
  token: string; source: SupportActivitySource | null;
  onSessionExpired: () => void; onNavigate: (section: DashboardSection) => void;
};
export default function SupportCard({ token, source, onSessionExpired, onNavigate }: Props) {
  const id = useId();
  const [data, setData] = useState<SupportCardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);
  const [viewNotice, setViewNotice] = useState("");
  const cardElement = useRef<HTMLDivElement>(null);
  const request = useRef<AbortController | null>(null);
  const viewRequest = useRef<AbortController | null>(null);
  const mounted = useRef(false);
  const url = supportCardURL(source);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; request.current?.abort(); viewRequest.current?.abort(); };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    void (async () => {
      try {
        const response = await fetch(url, { headers: { Authorization: `Bearer ${token}` },
          cache: "no-store", signal: controller.signal });
        if (!mounted.current || request.current !== controller) return;
        if (response.status === 401) { onSessionExpired(); return; }
        if (!response.ok) throw new Error("Підказки тимчасово недоступні. Решта кабінету працює як завжди.");
        const value: unknown = await response.json();
        if (!validSupportCard(value)) throw new Error("Не вдалося перевірити відповідь із підказкою.");
        if (mounted.current && request.current === controller) { setData(value); setError(""); }
      } catch (caught) {
        if (mounted.current && request.current === controller) setError(caught instanceof Error
          && caught.name !== "AbortError" ? caught.message : "Підказка не завантажилася. Можна спробувати ще раз.");
      } finally {
        window.clearTimeout(timeout);
        if (mounted.current && request.current === controller) { request.current = null; setLoading(false); }
      }
    })();
    return () => { controller.abort(); if (request.current === controller) request.current = null; };
  }, [token, url, reload, onSessionExpired]);

  function refresh() {
    request.current?.abort(); viewRequest.current?.abort();
    setData(null); setError(""); setViewNotice(""); setLoading(true); setReload((x) => x + 1);
  }

  useEffect(() => {
    const element = cardElement.current;
    if (!data || data.status !== "available" || !element || busy
      || typeof IntersectionObserver === "undefined") return;
    const offer = data.offer_token;
    const controller = new AbortController();
    viewRequest.current = controller;
    let timeout: number | undefined;
    const cleanup = observeSupportView(element, () => {
      timeout = window.setTimeout(() => controller.abort(), 15000);
      void (async () => {
        try {
          const response = await fetch("/api/v1/support/views", { method: "POST",
            headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
            body: JSON.stringify({ offer_token: offer }), signal: controller.signal });
          if (!mounted.current || controller.signal.aborted) return;
          if (response.status === 401) { onSessionExpired(); return; }
          if (response.status === 409) {
            setData(null); setLoading(true); setReload((x) => x + 1); return;
          }
          if (!response.ok) throw new Error();
          const value: unknown = await response.json();
          if (typeof value !== "object" || value === null || !("recorded" in value)
            || !("already_recorded" in value) || (value.recorded !== true && value.already_recorded !== true)) throw new Error();
          if (mounted.current && !controller.signal.aborted) setViewNotice("Ця підказка залишиться тут до оновлення сторінки. Наступна — не раніше ніж за 24 години.");
        } catch {
          if (mounted.current && !controller.signal.aborted) setViewNotice("Не вдалося підтвердити показ. Після оновлення ця підказка може повторитися.");
        } finally { if (timeout !== undefined) window.clearTimeout(timeout); }
      })();
    });
    return () => { cleanup(); controller.abort(); if (timeout !== undefined) window.clearTimeout(timeout); };
  }, [data, busy, token, onSessionExpired]);

  async function change(path: string, body: object, method = "POST") {
    if (!data || busy) return;
    request.current?.abort(); viewRequest.current?.abort();
    const controller = new AbortController(); request.current = controller;
    setBusy(true); setError(""); setViewNotice("");
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    try {
      const response = await fetch("/api/v1/support/" + path, { method,
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify(body), signal: controller.signal });
      if (!mounted.current || request.current !== controller) return;
      if (response.status === 401) { onSessionExpired(); return; }
      if (response.status === 409) { refresh(); return; }
      if (!response.ok || !validSupportPreferences(await response.json())) throw new Error();
      refresh();
    } catch {
      if (mounted.current && request.current === controller) {
        setData(null);
        setError("Зміна не підтверджена. Оновіть стан, щоб перевірити, чи вона збереглася.");
      }
    } finally {
      window.clearTimeout(timeout);
      if (mounted.current) setBusy(false);
      if (request.current === controller) request.current = null;
    }
  }

  const prefs = data?.preferences;
  return (
    <aside className="support-panel" aria-label="Підтримка у вашому темпі" aria-busy={loading || busy}>
      <div className="support-topline"><span className="support-label">ПІДТРИМКА У ВАШОМУ ТЕМПІ</span>
        {prefs?.enabled && <span className="support-status">Увімкнено</span>}</div>
      {loading ? <p className="support-muted" role="status">Завантажуємо налаштування…</p> : null}
      {error && <div className="support-muted" role="status"><p>{error}</p>
        <button type="button" className="secondary compact" onClick={refresh} disabled={busy}>Оновити стан</button></div>}
      {!loading && data && !busy && data.status === "available" && data.tip && <div ref={cardElement} className="support-tip">
        <div className="support-tip-heading"><h2 id={id + "-title"}>{data.tip.title}</h2>
          <button type="button" className="support-hide" aria-label="Більше не показувати цю підказку"
            onClick={() => void change("hidden-tips", { tip_id: data.tip!.id, revision: data.preferences.revision })}>Сховати</button></div>
        <p>{data.tip.body}</p>
        <button type="button" className="secondary compact support-cta" onClick={() => onNavigate(data.tip!.action_section)}>{data.tip.action_label}<span aria-hidden="true"> →</span></button>
        <details className="support-why"><summary>Чому ця підказка</summary><p>{data.tip.why}</p>
          <p>Правило враховує доступність записів. Вплив цих повідомлень на мотивацію чи вагу ще не оцінювали.</p>
          <ul>{data.tip.evidence.map((ref) => <li key={ref.id}><a href={ref.url} target="_blank" rel="noopener noreferrer">{ref.title} ({ref.year})</a></li>)}</ul>
          <p>Джерела пояснюють підхід до проєктування; вони не перевіряють ці тексти та інтервал показу.</p>
        </details>
        {viewNotice && <p className="support-footnote">{viewNotice}</p>}
      </div>}
      {!loading && data?.status === "disabled" && <div className="support-invitation">
        <div><h2 id={id + "-title"}>Трохи підтримки — якщо хочете</h2><p>Короткі підказки за вашими записами. Без оцінок і тиску; можна вимкнути будь-коли.</p></div>
        <button type="button" className="secondary compact" disabled={busy} onClick={() => void change("preferences", { revision: data.preferences.revision, enabled: true }, "PATCH")}>Увімкнути підказки</button>
      </div>}
      {!loading && (data?.status === "cooldown" || data?.status === "hidden") && <div>
        <h2 id={id + "-title"} className="support-small-title">{data.status === "cooldown" ? "Пауза між підказками" : "Цю підказку приховано"}</h2>
        <p className="support-muted">{data.status === "cooldown" ? "Нову підказку перевіримо при наступному завантаженні, щонайменше через 24 години після попереднього показу." : "Іншого повідомлення замість неї не підставляємо. Ви керуєте тим, що бачите."}</p>
      </div>}
      {prefs && <details className="support-settings"><summary>Налаштування підтримки</summary>
        <p>Покази підтверджує браузер, коли щонайменше половина картки видима одну секунду. Це не перевірка прочитання.</p>
        <p>Зберігаємо вибір, приховані підказки й останній підтверджений показ для паузи між ними. Відновлення підказок не скасовує паузу.</p>
        <div className="support-setting-actions">
          <button type="button" className="secondary compact" disabled={busy} onClick={() => void change("preferences", { revision: prefs.revision, enabled: !prefs.enabled }, "PATCH")}>{prefs.enabled ? "Вимкнути підказки" : "Увімкнути"}</button>
          <button type="button" className="secondary compact" disabled={busy || prefs.hidden_tip_ids.length === 0} onClick={() => void change("preferences", { revision: prefs.revision, reset_hidden: true }, "PATCH")}>Відновити приховані ({prefs.hidden_tip_ids.length})</button>
        </div>
      </details>}
    </aside>
  );
}
