import { useId } from "react";
import HelpTip from "./HelpTip";

type Measurement = {
  id: string;
  measured_at: string;
  weight_kg: string;
};

type Props = {
  measurements: Measurement[];
  timezoneName?: string;
  compact?: boolean;
};

const WIDTH = 720;
const HEIGHT = 300;
const LEFT = 70;
const RIGHT = 24;
const TOP = 24;
const BOTTOM = 66;

function formatWeight(value: number) {
  return value.toLocaleString("uk-UA", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

export default function WeightChart({ measurements, compact = false, timezoneName = Intl.DateTimeFormat().resolvedOptions().timeZone }: Props) {
  const titleId = useId();
  const descriptionId = useId();

  const points = measurements
    .map((item) => ({
      id: item.id,
      time: new Date(item.measured_at).getTime(),
      weight: Number(item.weight_kg),
    }))
    .filter(
      (item) => Number.isFinite(item.time) && Number.isFinite(item.weight),
    )
    .sort((a, b) => a.time - b.time);

  if (points.length === 0) {
    return (
      <section className="weight-chart">
        <div className="chart-title-row"><h3>Динаміка ваги</h3><HelpTip label="Як читати графік">Точки показують фактичні вимірювання. Лінія лише з’єднує записи. Вертикальна шкала наближена до їх діапазону; це не прогноз.</HelpTip></div>
        <p className="time-hint">
          Графік з’явиться після додавання вимірювань.
        </p>
      </section>
    );
  }

  const firstTime = points[0].time;
  const lastTime = points[points.length - 1].time;
  const minWeight = Math.min(...points.map((item) => item.weight));
  const maxWeight = Math.max(...points.map((item) => item.weight));

  const middleWeight = (minWeight + maxWeight) / 2;
  const weightRange = Math.max(1, (maxWeight - minWeight) * 1.3);
  const lowerWeight = middleWeight - weightRange / 2;
  const upperWeight = middleWeight + weightRange / 2;

  const plotWidth = WIDTH - LEFT - RIGHT;
  const plotHeight = HEIGHT - TOP - BOTTOM;

  function x(time: number) {
    if (firstTime === lastTime) return LEFT + plotWidth / 2;
    return LEFT + ((time - firstTime) / (lastTime - firstTime)) * plotWidth;
  }

  function y(weight: number) {
    return TOP + ((upperWeight - weight) / weightRange) * plotHeight;
  }

  const line = points
    .map((item) => `${x(item.time)},${y(item.weight)}`)
    .join(" ");

  const dateTicks =
    firstTime === lastTime
      ? [firstTime]
      : [firstTime, firstTime + (lastTime - firstTime) / 2, lastTime];

  return (
    <section className="weight-chart">
      <div className="chart-title-row"><h3>Динаміка ваги</h3><HelpTip label="Як читати графік">Точки показують фактичні вимірювання. Лінія лише з’єднує записи. Вертикальна шкала наближена до їх діапазону; це не прогноз.</HelpTip></div>
      <p className="time-hint">
        {points.length} вимірювань · {timezoneName}
      </p>

      <div className="chart-scroll">
        <svg
          className="weight-chart-svg"
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          role="img"
          aria-labelledby={`${titleId} ${descriptionId}`}
        >
          <title id={titleId}>Динаміка виміряної ваги</title>
          <desc id={descriptionId}>
            Горизонтальна вісь -- дата й час, вертикальна -- вага в кілограмах.
            Точні записи наведено в таблиці нижче. Діапазон ваги: від{" "}
            {formatWeight(minWeight)} до {formatWeight(maxWeight)} кг.
          </desc>

          <text x={LEFT} y={14} className="chart-axis-label">
            Вага, кг
          </text>

          {Array.from({ length: 5 }, (_, index) => {
            const value = lowerWeight + (weightRange * index) / 4;
            const position = y(value);

            return (
              <g key={index}>
                <line
                  x1={LEFT}
                  x2={WIDTH - RIGHT}
                  y1={position}
                  y2={position}
                  className="chart-grid"
                />
                <text
                  x={LEFT - 12}
                  y={position + 4}
                  textAnchor="end"
                  className="chart-tick"
                >
                  {formatWeight(value)}
                </text>
              </g>
            );
          })}

          {dateTicks.map((time, index) => {
            const date = new Date(time);

            return (
              <g key={time}>
                <text
                  x={x(time)}
                  y={HEIGHT - BOTTOM + 25}
                  textAnchor={
                    dateTicks.length === 1
                      ? "middle"
                      : index === 0
                        ? "start"
                        : index === dateTicks.length - 1
                          ? "end"
                          : "middle"
                  }
                  className="chart-tick"
                >
                  <tspan x={x(time)}>
                    {date.toLocaleDateString("uk-UA", {
                      day: "2-digit",
                      month: "2-digit",
                      year: "2-digit",
                      timeZone: timezoneName,
                    })}
                  </tspan>
                  <tspan x={x(time)} dy={17}>
                    {date.toLocaleTimeString("uk-UA", {
                      hour: "2-digit",
                      minute: "2-digit",
                      timeZone: timezoneName,
                    })}
                  </tspan>
                </text>
              </g>
            );
          })}

          {points.length > 1 && (
            <polyline points={line} className="chart-line" />
          )}

          {points.map((item) => (
            <circle
              key={item.id}
              cx={x(item.time)}
              cy={y(item.weight)}
              r={5}
              className="chart-point"
            >
              <title>
                {new Date(item.time).toLocaleString("uk-UA", { timeZone: timezoneName })}
                {": "}
                {formatWeight(item.weight)} кг
              </title>
            </circle>
          ))}
        </svg>
      </div>

      {!compact && <p className="time-hint">
        Вертикальна шкала наближена до діапазону ваших вимірювань. Точні
        значення та примітки -- у таблиці нижче.
      </p>}
    </section>
  );
}
