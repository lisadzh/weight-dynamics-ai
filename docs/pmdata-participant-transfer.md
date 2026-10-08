# PMData v0.4: перенос между участниками при доступной истории

## Вопрос и определения

Как меняется точность модели для участника, чьи записи полностью исключены из её
обучения и подбора параметров, относительно модели для известных участников на
тех же прогнозируемых датах и относительно Persistence?

Cold: модель обучалась и выбирала параметры только по другим людям. Личная история
веса в момент прогноза доступна и используется как вход. Это не zero-history cold start.
Warm: сохранённая модель fold 3 из v0.2, которая обучалась и выбирала параметры с
доступными прошлыми данными оцениваемых людей. Контрольные прогнозы не переобучаются.

Сравнение cold/warm оценивает совместное изменение обучения и выбора параметров при
исключении группы людей. В cold также меньше обучающих данных. Нельзя считать разницу
чистым причинным эффектом знакомства с одним человеком при неизменном объёме train.

## Участники и время

Берём 15 участников с candidate rows. Сортируем ID и назначаем группу i mod 5 + 1.

| Группа | Участники |
| --- | --- |
| 1 | p01, p06, p11 |
| 2 | p02, p07, p12 |
| 3 | p03, p08, p13 |
| 4 | p04, p09, p14 |
| 5 | p05, p10, p16 |

Для модели каждой группы все candidate rows этих людей исключаются из train/validation.
Её evaluation содержит только людей этой группы. Каждый оцениваемый человек появляется
только в одном holdout group. p15 не имеет candidate weights и не включён.
Разбиение детерминированное, не стратифицированное по полу; гендерное равенство
качества из этого эксперимента не следует. Другие группировки требуют отдельной проверки.

Одна общая временная схема — fold 3 предыдущего эксперимента:
- train origins до 21 декабря 2019; target и доступность метки тоже до этой даты;
- validation origins 21 декабря – 10 января; target и доступность строго до 11 января;
- evaluation origins 11–17 января; target и доступность строго до 1 февраля 2020.

Сначала применяются временные границы и purge, затем participant exclusion.
Ни будущие значения целевого веса, ни записи отложенного человека не входят в train
или validation его модели. Доступная история этого человека входит только в
его prediction context, как внесённые пользователем измерения.

В предоставленном выпуске evaluation содержит 64 строки от 14 людей на 7 дней и
63 от 13 людей на 14 дней. У p08 нет подходящих evaluation rows обоих горизонтов,
у p16 нет подходящих evaluation rows на 14 дней. Они остаются в назначении групп;
отсутствие оценки не трактуется как хороший или плохой прогноз.

Это development диагностика исключения участников из обучения на уже рассмотренном
датасете. Участники ранее встречались в других экспериментах. Это не новый невиданный
независимый тест и не проверка другой популяции. Общие календарные события могут
связывать людей; малая выборка и исходные предположения подготовки сохраняются.

## Модели и сравнения

Исследуем Delta: absolute target − last known weight; к выходу модели прибавляется
last known weight, все ошибки вычисляются в кг будущего веса.
Ridge и Random Forest, W и WPL, исходная сетка из v0.2. Всего 160 обученных вариантов:
5 holdout groups × 2 horizons × 2 feature groups × (5 Ridge + 3 RF).
Persistence не обучается. Параметры каждого семейства/группы выбираются только на
validation других людей, и общий выбор среди четырёх вариантов и Persistence — тоже.
При равенстве выигрывает Persistence. До evaluation записываются все 10 решений.
Imputer/scaler/категории обучаются только на оставшемся train; refit до evaluation нет.

Warm predictions берутся из сохранённых forecast rows fold 3. Проверяются совпадение
версий ML-библиотек, хеша candidates, первого helper и конфигураций сетки/признаков.
Не переустанавливайте окружение между этими сравнениями без нового протокола.
Новая версия NumPy/sklearn может менять результат и нарушить сопоставимость.

На одинаковых ключах participant/origin/target сравниваются:
- cold и warm модели одного family/group;
- каждая cold модель и Persistence;
- Cold ValidationPolicy, то есть реально выбранный по validation вариант каждой группы.

Отрицательное cold_minus_warm означает меньшую ошибку cold; это возможно и не означает
ошибку расчёта. Например, исключение части данных и другая настройка могут изменить
прогнозы. Причину нужно исследовать, а не объявлять установленной по одной разнице.
Отрицательное cold_minus_persistence означает меньшую среднюю ошибку cold относительно
базовой линии. На таких размерах выборки это не доказательство статистической значимости.
Не сравнивайте эти January MAE напрямую с February MAE v0.1 или с более широким
pooled evaluation v0.2: здесь другая общая оценочная выборка.

## Запуск

Новые файлы:
- scripts/run_pmdata_participant_transfer.py
- scripts/verify_pmdata_participant_transfer.py
- docs/pmdata-participant-transfer.md

Первый скрипт импортирует run_pmdata_experiment.py и run_pmdata_rolling_experiment.py
из той же scripts folder. Их main не запускается при импорте. Эти сохранённые файлы
должны оставаться на месте; не заменяйте их при копировании нового архива.
Дополнительных зависимостей нет. Предыдущие данные и результаты не перезаписываются.

```powershell
.\.venv\Scripts\python.exe .\scripts\run_pmdata_participant_transfer.py --input .\data\processed\pmdata\v01 --reference .\reports\generated\pmdata\rolling_v02 --output .\reports\generated\pmdata\participant_transfer_v04
if ($LASTEXITCODE -ne 0) { throw "Participant transfer experiment failed." }
.\.venv\Scripts\python.exe .\scripts\verify_pmdata_participant_transfer.py --input .\data\processed\pmdata\v01 --reference .\reports\generated\pmdata\rolling_v02 --output .\reports\generated\pmdata\participant_transfer_v04
if ($LASTEXITCODE -ne 0) { throw "Participant transfer verification failed." }
```

Вход v0.2 должен иметь PASS от своего verifier. Новая output folder должна быть пустой;
для повторения укажите новую. Не используйте Python -O: проверки содержат assert.

## Выходы и проверки

protocol.json фиксирует назначения и временную схему до обучения;
participant_membership.csv фиксирует людей каждой части; split_counts.csv — размеры;
validation_trials.csv — 160 вариантов; selection_before_evaluation.json — 10 выборов;
predictions.csv — 1270 прогнозов; metrics.csv — 20 строк (cold/warm/baseline/cold policy);
paired_transfer_comparison.csv — 8 сравнений cold/warm/baseline; run_metadata.json —
версии, хеши источника, контрольных прогнозов и скриптов. Размеры относятся к этому выпуску.

Независимый verifier стандартной библиотекой пересчитывает размеры частей по исходным
candidates и ошибки по прогнозам. Проверяет исключение людей, границы времени,
одинаковые evaluation rows, соответствие warm controls, минимум validation и применение
записанного cold selection. Он не доказывает фактическую применимость к населению.

Ограничения: одна временная схема, одна группировка, небольшие train/evaluation,
доступная личная история, уже просмотренные данные, зависимости по людям и времени,
округление весов и предположения о доступности wellness. Здесь нет доверительных
интервалов нового сравнения: интервалы v0.3 нельзя переносить на другую выборку.
Результат описывает перенос в данной постановке, без причинных/клинических утверждений.

Код и методика сохраняются в Git. Выходы находятся в исключённой reports/generated.
Артефакт API не создаётся и не заменяется. Выводы оформляются по вашему запуску.

## Observed results from the local participant-transfer run

The independent verifier passed: 1,270 saved predictions and 20 metric
groups were checked.

For the 7-day horizon, evaluation included 64 forecasts from 14 participants.
Persistence and the validation-selected policy produced identical predictions:
pooled MAE was 0.318750 kg and participant-macro MAE was 0.373929 kg.

For the 14-day horizon, evaluation included 63 forecasts from 13 participants.
Persistence achieved pooled MAE of 0.436508 kg and participant-macro MAE
of 0.558425 kg. The validation-selected policy achieved pooled MAE
of 0.555804 kg and participant-macro MAE of 0.641635 kg.
Its pooled MAE exceeded persistence by 0.119296 kg, approximately 27.3%.

All eight evaluated cold model configurations had higher pooled MAE
than persistence on their matched evaluation rows.

These results do not demonstrate a consistent advantage from the evaluated
machine-learning models over persistence. Held-out participants still supplied
their own historical measurements as prediction inputs; this experiment
does not evaluate forecasting without personal history.

The findings are limited to the existing PMData development data, the specified
temporal window and participant grouping. They do not establish population
generalization. Confidence intervals from the earlier error-analysis stage
must not be applied to this different evaluation cohort.
