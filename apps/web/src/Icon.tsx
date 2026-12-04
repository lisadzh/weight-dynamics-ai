import type { CSSProperties } from "react";
export type IconName = "overview" | "weight" | "daily" | "forecast" | "profile" | "science" | "logout" | "arrow" | "plus" | "sprout" | "sun" | "water" | "steps" | "sleep" | "stress" | "food" | "protein" | "grain" | "fat";
const paths: Record<IconName, string> = {
  overview: "M3 10 12 3l9 7M6 9v12h12V9M10 21v-7h4v7",
  weight: "M6 4h12a3 3 0 0 1 3 3v12a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V7a3 3 0 0 1 3-3ZM7 10a5 5 0 0 1 10 0M12 10l3-3",
  daily: "M5 4h14v17H5zM9 2v4m6-4v4M8 11h8m-8 4h5",
  forecast: "M3 19 8 12l5 3 8-11M16 4h5v5",
  profile: "M16 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM4 21a8 8 0 0 1 16 0",
  science: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 11v6m0-10v.1",
  logout: "M10 4H4v16h6m5-12 4 4-4 4m-7-4h11",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  sprout: "M12 21v-9M12 15C5 15 3 10 4 5c5 0 8 3 8 8M12 11c0-5 3-8 8-8 1 5-1 9-8 9",
  sun: "M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2",
  water: "M12 2C9 7 5 11 5 15a7 7 0 0 0 14 0c0-4-4-8-7-13ZM8 15a4 4 0 0 0 4 4",
  steps: "M8 3c3-1 5 2 4 5l-2 5-5-2 1-5c0-1 1-2 2-3ZM5 14l4 1-1 4c-1 3-5 2-5-1ZM18 8c3 0 4 3 2 6l-3 4-4-3 2-5 3-2ZM12 18l4 3-2 2-4-2Z",
  sleep: "M20 15A9 9 0 1 1 9 3a7 7 0 0 0 11 12Z",
  stress: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM8 9h1m6 0h1M8 16c2-2 6-2 8 0",
  food: "M4 3v7m3-7v7M2 7h7m-4 3v11M18 3c-4 2-4 8 0 8h2V3h-2Zm2 8v10",
  protein: "M8 6c-2-4-6-2-5 1l2 2c-4 4-1 10 4 9l6-5 3 2c3 1 5-3 2-5l-2-1c2-3-2-6-4-4Z",
  grain: "M6 22 18 2M10 16c-5 0-6-3-5-5 4 0 6 1 5 5Zm3-5c-5 0-6-3-5-5 4 0 6 1 5 5Zm-3 5c1-4 4-5 7-4 0 4-3 6-7 4Zm3-5c1-4 4-5 7-4 0 4-3 6-7 4Z",
  fat: "M12 3c-5 0-9 7-9 12a9 9 0 0 0 18 0c0-5-4-12-9-12ZM16 15a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
  plus: "M12 4v16M4 12h16",
};
export default function Icon({ name, style }: { name: IconName; style?: CSSProperties }) {
  return <svg className="wd-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={style}><path d={paths[name]} /></svg>;
}
