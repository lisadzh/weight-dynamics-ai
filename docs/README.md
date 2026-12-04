# Документація Weight Dynamics

Для першого знайомства відкрийте [головний README](../README.md). Записки нижче описують різні етапи: частина фіксує історичні рішення й експерименти, тому їхні команди і параметри не завжди стосуються поточної версії застосунку.

## Запустити й показати

- [Локальний запуск](quick-start.md) – API, база й вебінтерфейс.
- [Сценарій демонстрації](thesis-demo-setup.md) – що показати у звичайному кабінеті й адмінпанелі.
- [П’ять вигаданих профілів](demo-accounts.md) – готова історія вимірювань, щоденник і дані активності.
- [Адміністрування](admin-operations.md) – можливості ролі й ручні перевірки.
- [Налаштування моделей](research-model-environment.md) – підключення файлів W і WA.

## Прочитати результати PMData

| Записка | Про що вона |
| --- | --- |
| [Перший експеримент](pmdata-first-experiment.md) | Початковий порівняльний запуск. |
| [Послідовні часові зрізи](pmdata-rolling-experiment.md) | Порівняння цілей «вага» та «зміна ваги» з простим базовим прогнозом. |
| [Перенесення між учасниками](pmdata-participant-transfer.md) | Оцінка на учасниках, дані яких не використовували для навчання відповідної моделі. |
| [Аналіз помилок](pmdata-error-analysis.md) | Розбір розподілу помилок і випадків, де моделі програвали. |
| [Експеримент з активністю](pmdata-activity-experiment.md), [абляція](pmdata-activity-ablation.md) | Порівняння наборів ознак і розбір внеску різних груп показників активності. |
| [Стійкість результатів](pmdata-activity-robustness.md), [графіки](pmdata-research-figures.md) | Розкид між учасниками й відтворення візуалізацій. |
| [Експорт W і WA](pmdata-research-artifact-export.md), [контракт артефакту](research-forecast-artifact.md) | Які результати експерименту використовує застосунок. |

### Від сирих записів до ознак

- [Підготовка PMData](pmdata-preparation.md), [аудит активності](pmdata-activity-audit.md), [ознаки активності](pmdata-activity-features.md).
- [Узгодження ознак ваги](pmdata-application-feature-alignment.md) та [ознак активності](pmdata-activity-feature-alignment.md) між дослідженням і застосунком.
- [Підготовка щоденних вимірювань](daily-weight-preparation.md), [записів щоденника](daily-health-preparation.md) і [спільного датасету](daily-dataset-preparation.md).
- [Ознаки ваги](weight-history-features.md), [ознаки щоденника](health-history-features.md), [підготовка даних](preprocessing.md) і [ціль прогнозу](weight-forecast-target.md).
- [Датасет для прогнозу](forecast-dataset.md) та [часове розбиття](temporal-split.md).

## Реалізація

- Прогноз ваги: [підготовка даних із застосунку](application-research-weight-adapter.md), [API й пояснення](research-weight-forecast-api.md).
- Прогноз з активністю: [формат і перевірка файлу](activity-csv-preview.md), [імпорт](activity-import-api.md), [попередня перевірка](application-research-activity-preview.md), [API](research-activity-forecast-api.md), [інтерфейс](activity-forecast-interface.md).
- Картки підтримки: [правила й джерела](motivation-support-protocol.md), [API та інтерфейс](support-cards-api-interface.md).

## Історія розробки

Ці записки залишено для відтворюваності рішень. Для поточного запуску використовуйте [окрему інструкцію](quick-start.md).

- Ранні модельні експерименти: [базові моделі](baseline-model.md), [випадковий ліс](random-forest-model.md), [матриця порівнянь](model-matrix.md), [відбір моделі](model-selection.md).
- Початковий конвеєр: [контракт навчання](forecast-training-contract.md), [артефакт](model-artifact.md), [виведення](model-inference.md), [пояснення](model-explanation.md).
- Оформлення: [редизайн](desktop-redesign.md), [уточнення](desktop-refinement-step28.md), [доопрацювання](desktop-polish-step29.md).
