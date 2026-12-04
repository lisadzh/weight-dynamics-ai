# Локальний запуск

Потрібні Python 3.11, Node.js 24 і Docker з Compose. Нижче команди для PowerShell з кореня проєкту.

## База і сервер

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e '.[dev,ml]'
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
```

У `.env` задайте пароль PostgreSQL у `POSTGRES_PASSWORD` і відповідний пароль у `WEIGHT_AI_DATABASE_URL`. Для першого запуску можна взяти довгий випадковий пароль із літер та цифр, щоб не кодувати спецсимволи в адресі. Замініть також шаблонний `WEIGHT_AI_JWT_SECRET_KEY` на випадковий ключ. Цей файл залишається локальним.

```powershell
docker compose up -d --wait db
& .\.venv\Scripts\python.exe -m alembic upgrade head
& .\.venv\Scripts\python.exe -m uvicorn weight_dynamics.api.main:app --host 127.0.0.1 --port 8000
```

Відкрийте [перевірку API](http://127.0.0.1:8000/api/v1/health). Вона підтверджує, що сервер відповідає; перевірку бази та моделей виконує відповідна дія у застосунку.

## Інтерфейс

В окремому вікні PowerShell, знову з кореня проєкту:

```powershell
Set-Location apps/web
npm ci
npm run dev
```

Відкрийте [Weight Dynamics](http://127.0.0.1:5173/). Для адмінпанелі скористайтеся посиланням **«Вхід адміністратора»** на головній. [Налаштування ролі та сценарій показу](thesis-demo-setup.md).

## Що додати для прогнозів

Кабінет, щоденник та адмінпанель доступні після запуску сервера й бази. Прогнози W і WA окремо потребують сумісних файлів моделей. [Як відтворити їх з дослідницьких результатів](pmdata-research-artifact-export.md) і [як підключити локальні файли](research-model-environment.md). Після зміни налаштувань перезапустіть API.

## Перевірки

Для фронтенда в `apps/web` виконайте:

```powershell
npm run build
npm run lint
node scripts/check-overview.mjs
node scripts/check-support.mjs
node scripts/check-activity-forecast.mjs
```

Для тестів Python без окремої тестової PostgreSQL з кореня проєкту:

```powershell
& .\.venv\Scripts\python.exe -m pytest -m 'not integration'
```
