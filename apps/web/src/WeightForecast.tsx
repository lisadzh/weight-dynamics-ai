import { useState } from "react";
import ResearchWeightForecast from "./ResearchWeightForecast";
import ResearchActivityForecast from "./ResearchActivityForecast";
import type { SupportActivitySource } from "./supportData";
import "./ResearchWeightForecast.css";

type Props = {
  onActivityContext?: (source: SupportActivitySource | null) => void;
  timezoneName?: string;
  token: string;
  onSessionExpired: () => void;
};

const modes = [
  ["weight", "За історією ваги"],
  ["activity", "З даними активності"],
] as const;

export default function WeightForecast(props: Props) {
  const [mode, setMode] = useState<(typeof modes)[number][0]>("weight");

  return <>
    <div className="forecast-modes" role="group" aria-label="Спосіб розрахунку">
      {modes.map(([value, label]) => (
        <button key={value} type="button" aria-pressed={mode === value} onClick={() => {
          if (mode === value) return;
          props.onActivityContext?.(null);
          setMode(value);
        }}>{label}</button>
      ))}
    </div>
    {mode === "activity" ? (
      <ResearchActivityForecast
        key={`${props.token}:${props.timezoneName ?? "UTC"}`}
        token={props.token}
        timezoneName={props.timezoneName ?? "UTC"}
        onSessionExpired={props.onSessionExpired}
        onActivityContext={props.onActivityContext}
      />
    ) : <ResearchWeightForecast {...props} />}
  </>;
}
