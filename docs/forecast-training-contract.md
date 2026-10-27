# Forecast training contract: compatible transition

## Problem and resulting behavior

Previously the API accepted horizons from 1 to 365 days without checking whether
the configured artifact had been trained for that horizon. The demonstration
builder uses seven-day targets. Artifact metadata did not identify its dataset
source or its supported horizons, and the UI's synthetic-data label was static.

The artifact now carries an optional immutable `WeightForecastTrainingContract`.
The API requires it, validates the requested horizon before calculation and
returns public model metadata. An uncontracted legacy artifact returns HTTP 503
with code `forecast_contract_missing`. An unsupported horizon returns HTTP 422
with code `unsupported_forecast_horizon` and the declared supported horizons.

This step does not integrate a PMData model or replace the existing feature
preparation pipeline. It makes provenance, scope and explanation semantics
explicit before that later integration.

## Declared scope

The contract stores:

* Contract version 1.
* Source kind: synthetic or research, logical source name and SHA-256 fingerprint.
* Unique sorted tuple of supported horizons in 1..365 days.
* Minimum number of distinct observed weight dates, using the user's timezone.
* Feature schema `application_daily_v1` and target `absolute_weight_kg`.

Only the current 92-feature application schema and absolute-weight target are
supported. A research delta model or a PMData-specific feature schema is rejected
instead of silently interpreted as an absolute-weight application model.
The 184-feature transformed schema is still checked by the existing validator.

The contract is a builder's declaration, not proof that the data, trained horizon
or accuracy claims are true. Export code must derive its declarations from the
actual training procedure. The updated demonstration builder declares its actual
seven-day horizon and fingerprints canonical JSON of its synthetic observations.
It remains a demonstration, with no real-data accuracy claim.

`minimum_weight_days` currently counts all distinct observed dates available to
the service, not five days in the previous fourteen. It is an input requirement,
not an accuracy guarantee. The demonstration declares one observed day, matching
its existing service behavior. PMData's history/staleness conditions will require
an explicitly aligned adapter; this contract does not claim they are implemented.

## Legacy serialization

The outer artifact format remains 1 because the feature/model representation is
unchanged. The optional field is appended with a default of None. The loader
normalizes shorter old frozen/slotted pickle states to None without inventing
provenance or inferring a training horizon from a filename.

Existing offline artifact checks remain usable with legacy objects. Low-level
inference/explanation validate horizons whenever a contract is present. The API
and service require a contract, so legacy files cannot serve API forecasts.
Do not attach an unverified contract to an old file merely to bypass this guard.
Rebuild from its training source under the declared procedure.

## API and interface

The success response includes required `model_contract` metadata: source kind,
source name, supported horizons, target/schema identifiers, minimum weight days
and explanation method. Fingerprints, paths and internal model objects are not
returned by this metadata object. Response validation checks its horizon against
the supported set.

The UI reads the source kind from the response, distinguishes synthetic and
research output, handles the new error codes and rejects a response missing the
contract. Its requested horizon stays at seven days in this step.

The explanation identifier is `zero_ablation_transformed`. Each transformed
feature is replaced with zero separately and the prediction change is measured.
This is sensitivity analysis, not SHAP, causal attribution or an additive
decomposition for arbitrary nonlinear models. User-facing wording is corrected
accordingly. The zero-vector reference prediction is not persistence.

## Apply and verify locally

1. Confirm the project has no unrelated changes. Stop the API with Ctrl+C before
   replacing source files, then copy the patch folders into the project root.
2. Run Ruff on changed Python files. Run non-database tests, including the new
   modeling/API contract tests and response-schema tests.
3. Run frontend build and lint. No package.json or dependency lockfile is changed
   by the patch, so use the existing frontend installation.
4. Build a new synthetic artifact under a new filename:

```powershell
& .\.venv\Scripts\python.exe .\scripts\build_demo_forecast_artifact.py `
    --output .\artifacts\demo_weight_forecast_contract_v1.joblib
```

The builder rejects an existing destination. Preserve the old artifact. If the
new name already exists from a previous completed run, use a new filename.

5. Start the API with the new path in that server's PowerShell session:

```powershell
$env:WEIGHT_AI_MODEL_ARTIFACT_PATH = (
    Resolve-Path .\artifacts\demo_weight_forecast_contract_v1.joblib -ErrorAction Stop
).Path

& .\.venv\Scripts\python.exe -m uvicorn weight_dynamics.api.main:app --reload
```

Environment variables in another terminal do not change an already running
server's settings. Restart the API after selecting the path. If using .env for
later starts, update the existing artifact-path entry there deliberately; never
commit .env. The change is not persisted to .env by these commands.

6. Start the frontend as usual. Log in and request a seven-day forecast. Check
   the synthetic-data label and explanation details. A fourteen-day request to
   this artifact must return 422 with supported horizons [7]. A legacy artifact
   must return 503 rather than be labeled as research or synthetic by inference.

## Tests and practical limits

New tests exercise contract validation, old slotted serialization, round-trip
metadata, rejection before model/repository calls, distinct-day requirements,
API error mapping, safe public metadata and response-horizon consistency.
Existing PostgreSQL integration fixtures now declare their mocked model scope;
successful mocked API responses also assert the new metadata object.

The local code review runs unit/API tests without a database, the demo builder,
Ruff and frontend build/lint. PostgreSQL integration tests need the project's
isolated test database; do not point them at the application's working database.
No database schema changes or migrations are included in this step.

## Next integration boundary

Align training and serving feature calculations, availability rules, units,
profile semantics and target reconstruction before exporting a real PMData
artifact. Manual active minutes cannot silently stand in for Fitbit intensity
categories. The current pipeline still does not pass age, height or source gender
into the numeric forecast. Persistence remains a separate research baseline;
the application's median DummyRegressor is not that baseline. No new claim of
ML superiority or personal forecast accuracy is introduced by this metadata work.
