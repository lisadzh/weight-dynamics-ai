import MeasurementDialog from "./MeasurementDialog";
import Icon from "./Icon";
import type { IconName } from "./Icon";
const cards: { title: string; body: string; detail: string; icon: IconName }[] = [
  { title: "Перший запис -- уже початок", body: "Достатньо одного фактичного вимірювання, щоб почати свою історію.", detail: "Запишіть дату, час і вагу. Не потрібно вигадувати минулі вимірювання або заповнювати всі поля щоденника.", icon: "sprout" },
  { title: "Поверніться у своєму темпі", body: "Після перерви можна просто додати новий запис.", detail: "Для основного прогнозу остання денна вага має бути не старшою 7 днів. Перерва не обнуляє збережену історію.", icon: "sun" },
  { title: "Ваша історія поступово зростає", body: "Кожна дата з вимірюванням додає контекст для спостереження.", detail: "Моделі потрібні щонайменше 5 різних дат за останні 14 днів. Кілька записів однієї дати утворюють денне середнє, а не додаткові дні.", icon: "daily" },
  { title: "Вказуйте лише відомі дані", body: "Порожнє поле краще за випадкове число.", detail: "Пропуск не дорівнює нулю. Для додаткової моделі активності потрібні окремі категорії пристрою; ручні активні хвилини не є їх заміною.", icon: "water" },
  { title: "Оцінка -- привід розібратися", body: "Порівняйте прогноз із простим орієнтиром і прочитайте пояснення.", detail: "Прогноз не обіцяє результату. Знак плюс або мінус у поясненні показує чутливість моделі, а не рекомендацію змінити показник.", icon: "science" },
];
export default function SupportLibrary({ onClose }: { onClose: () => void }) {
  return <MeasurementDialog title="Картки підтримки" onCancel={onClose}>
    <p className="library-intro">Відкривайте та перечитуйте будь-коли. Це довідкові картки: їх відкриття не створює автоматичного показу й не змінює паузу між підказками.</p>
    <div className="support-library-grid">{cards.map((card) => <article className="library-card" key={card.title}>
      <Icon name={card.icon} /><h3>{card.title}</h3><p>{card.body}</p><details><summary>Докладніше</summary><p>{card.detail}</p></details>
    </article>)}</div>
    <button type="button" className="secondary" onClick={onClose}>Закрити картки</button>
  </MeasurementDialog>;
}
