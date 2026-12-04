export type OverviewMeasurement = { id: string; measured_at: string; weight_kg: string; note: string | null };
export function validMeasurement(value: unknown): value is OverviewMeasurement {
  if (typeof value !== "object" || value === null) return false;
  const row = value as Record<string, unknown>;
  return typeof row.id === "string" && row.id.length > 0 && typeof row.measured_at === "string"
    && /(?:Z|[+-]\d{2}:\d{2})$/.test(row.measured_at) && Number.isFinite(Date.parse(row.measured_at))
    && typeof row.weight_kg === "string" && row.weight_kg.trim().length > 0
    && Number.isFinite(Number(row.weight_kg)) && Number(row.weight_kg) >= 20 && Number(row.weight_kg) <= 500
    && (row.note === null || typeof row.note === "string");
}
export function dayNumber(instant: Date, timezone: string): number {
  const parts = new Intl.DateTimeFormat("en-CA", { timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(instant);
  const part = (name: string) => Number(parts.find((p) => p.type === name)?.value);
  return Date.UTC(part("year"), part("month") - 1, part("day")) / 86400000;
}
export function summarizeOverview(rows: OverviewMeasurement[], now: Date, timezone: string) {
  const origin = dayNumber(now, timezone);
  const days = new Map<number, number[]>();
  const recent = rows.filter((row) => {
    const time = new Date(row.measured_at); const age = origin - dayNumber(time, timezone);
    return time.getTime() <= now.getTime() && age >= 0 && age < 14;
  }).sort((a, b) => Date.parse(b.measured_at) - Date.parse(a.measured_at));
  for (const row of recent) {
    const day = dayNumber(new Date(row.measured_at), timezone);
    days.set(day, [...(days.get(day) ?? []), Number(row.weight_kg)]);
  }
  const sevenDays = [...days].filter(([day]) => origin - day < 7);
  const dailyMeans = sevenDays.map(([, weights]) => weights.reduce((a, b) => a + b, 0) / weights.length);
  return { recent, observedDays14: days.size, observedDays7: sevenDays.length,
    mean7: dailyMeans.length ? dailyMeans.reduce((a, b) => a + b, 0) / dailyMeans.length : null };
}
