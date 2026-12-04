export type SupportActivitySource = {
  source_name: string;
  source_kind: "wearable_export" | "synthetic_demo";
};
export const TIP_IDS = ["start_history", "refresh_history", "build_history", "activity_gaps", "read_forecast"] as const;
export type TipID = typeof TIP_IDS[number];
export type SupportPreferences = {
  enabled: boolean; hidden_tip_ids: string[]; revision: number; last_shown_at: string | null;
};
export type SupportTip = {
  id: TipID; title: string; body: string; action_label: string;
  action_section: "weight" | "forecast"; why: string; evidence_role: "design_rationale_only";
  evidence: { id: string; title: string; year: number; url: string;
    evidence_role: "design_rationale" | "efficacy_limitation" }[];
};
export type SupportCardData = {
  policy_version: "support_rules_v1"; generated_at: string; preferences: SupportPreferences;
  status: "available" | "disabled" | "cooldown" | "hidden";
  tip: SupportTip | null; offer_token: string | null; expires_at: string | null;
};
const object = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null && !Array.isArray(x);
const text = (x: unknown): x is string => typeof x === "string" && x.length > 0 && x.length <= 2000;
const timestamp = (x: unknown): x is string => typeof x === "string"
  && /(?:Z|[+-]\d{2}:\d{2})$/.test(x) && Number.isFinite(Date.parse(x));
const evidenceLinks = new Map([
  ["burke2011", "https://pubmed.ncbi.nlm.nih.gov/21185970/"],
  ["nahumshani2018", "https://pubmed.ncbi.nlm.nih.gov/27663578/"],
  ["smarter2022", "https://pubmed.ncbi.nlm.nih.gov/35787516/"],
]);
export function validSupportPreferences(x: unknown): x is SupportPreferences {
  return object(x) && typeof x.enabled === "boolean" && Number.isSafeInteger(x.revision)
    && Number(x.revision) >= 0 && Array.isArray(x.hidden_tip_ids) && x.hidden_tip_ids.length <= 128
    && x.hidden_tip_ids.every((id) => typeof id === "string" && id.length > 0 && id.length <= 64)
    && (x.last_shown_at === null || timestamp(x.last_shown_at));
}
export function validSupportCard(x: unknown): x is SupportCardData {
  if (!object(x) || x.policy_version !== "support_rules_v1" || !timestamp(x.generated_at)
    || !validSupportPreferences(x.preferences)) return false;
  if (x.status !== "available") return ["disabled", "cooldown", "hidden"].includes(String(x.status))
    && x.tip === null && x.offer_token === null && x.expires_at === null
    && (x.status === "disabled" ? !x.preferences.enabled : x.preferences.enabled);
  const tip = x.tip;
  return x.preferences.enabled && object(tip) && TIP_IDS.includes(tip.id as TipID)
    && [tip.title, tip.body, tip.action_label, tip.why].every(text)
    && ["weight", "forecast"].includes(String(tip.action_section))
    && tip.evidence_role === "design_rationale_only" && Array.isArray(tip.evidence)
    && tip.evidence.length > 0 && tip.evidence.length <= 3 && tip.evidence.every((ref) => object(ref)
      && evidenceLinks.get(String(ref.id)) === ref.url && text(ref.title)
      && Number.isInteger(ref.year) && ["design_rationale", "efficacy_limitation"].includes(String(ref.evidence_role)))
    && typeof x.offer_token === "string" && x.offer_token.length > 0 && x.offer_token.length <= 4096
    && timestamp(x.expires_at) && Date.parse(x.expires_at) > Date.parse(x.generated_at);
}
export function validSupportView(x: unknown): x is {
  recorded: boolean; already_recorded: boolean; shown_at: string;
} {
  return object(x) && typeof x.recorded === "boolean" && typeof x.already_recorded === "boolean"
    && x.recorded !== x.already_recorded && timestamp(x.shown_at);
}

export function supportCardURL(source: SupportActivitySource | null) {
  return "/api/v1/support/card" + (source ? "?" + new URLSearchParams(source).toString() : "");
}

/** A reported visible interval, not evidence of reading or a health outcome. */
export function observeSupportView(
  element: Element, onView: () => void,
  env: Pick<Window, "setTimeout" | "clearTimeout"> & {
    document: Pick<Document, "visibilityState" | "addEventListener" | "removeEventListener">;
    IntersectionObserver: typeof IntersectionObserver;
  } = window,
) {
  let intersecting = false, done = false, timer: number | undefined;
  const cancel = () => { if (timer !== undefined) env.clearTimeout(timer); timer = undefined; };
  const schedule = () => {
    cancel();
    if (!done && intersecting && env.document.visibilityState === "visible") {
      timer = env.setTimeout(() => {
        timer = undefined;
        if (!done && intersecting && env.document.visibilityState === "visible") {
          done = true; onView();
        }
      }, 1000);
    }
  };
  const observer = new env.IntersectionObserver((entries) => {
    intersecting = entries.some((entry) => entry.target === element && entry.isIntersecting && entry.intersectionRatio >= 0.5);
    schedule();
  }, { threshold: [0, 0.5] });
  observer.observe(element);
  env.document.addEventListener("visibilitychange", schedule);
  return () => { done = true; cancel(); observer.disconnect(); env.document.removeEventListener("visibilitychange", schedule); };
}
