# Source-specific PMData WA forecast

## What is added

An independent `POST /api/v1/weight-forecasts/research-activity` endpoint serves a
trusted, locally exported PMData WA delta artifact. It uses the existing
application W adapter, the imported-activity repository and the shared A formulas.
Existing W-only and synthetic-demo forecast endpoints are unchanged. No database
migration, new training, hyperparameter selection or frontend change is included.

The frozen v13 `WA.joblib` is a seven-day, lag-one replay of the existing v08 fold,
not a new test or a final production fit. The endpoint validates artifact format,
runtime versions, numeric schema and preprocessing through the existing artifact
loader, then requires declared source `pmdata`, group `WA` and delta target.
A W artifact, synthetic-source artifact or absolute-target artifact is rejected.
Only trusted local joblib files may be loaded.

## Configure and start

From the project root in PowerShell, configure the WA path in the same terminal
that will start Uvicorn:

```powershell
$env:WEIGHT_AI_RESEARCH_ACTIVITY_MODEL_ARTIFACT_PATH = (
    Resolve-Path .\reports\generated\pmdata\artifact_export_v13\WA.joblib -ErrorAction Stop
).Path

& .\.venv\Scripts\python.exe -c "from weight_dynamics.api.research_activity_dependencies import get_research_activity_artifact; a=get_research_activity_artifact(); print(a.contract.source_name, a.contract.feature_group, a.contract.horizon_days, a.contract.activity_lag_days, len(a.input_feature_names))"
```

The expected declaration is group WA, seven-day horizon, lag one and 14 input
features. Runtime mismatch means the artifact must be rebuilt/exported in the
serving environment; do not suppress version checks. Do not substitute W or a
synthetic demo model. The loader is cached by path, so restart the API after
changing its artifact or configuration. The environment variable is scoped to the
terminal; if persistent configuration is desired, add that setting to the local
ignored `.env` without sharing its other contents.

## Request and response

Authenticate normally. Example request for an explicitly synthetic activity file:

```json
{
  "horizon_days": 7,
  "source_kind": "synthetic_demo",
  "source_name": "activity_preview_fixture_v1"
}
```

For a real import use `wearable_export`, which is the default, and the exact
declared source name in that CSV. The source timezone must equal the authenticated
profile timezone (UTC if there is no profile). The request does not accept a
user ID, cutoff, timezone override, arbitrary lag or client-supplied feature vector.

The response contains the reconstructed predicted weight, Persistence (the
latest usable application daily mean), change from Persistence, local origin and
target dates, generation time, weight history coverage, the model's public
contract and `activity_context`. The context includes the input source kind/name,
timezone, activity window, used import IDs, observed calendar days, all eight
activity features and a list of missing mean features.

Model provenance `pmdata` describes the model's declared training source.
`activity_context.source_kind` separately describes the selected input file.
Synthetic inputs are not relabelled as real wearable observations. Paths and
training fingerprints are not exposed. Successful responses use `Cache-Control:
no-store`. This endpoint does not compute feature impacts, SHAP, confidence
intervals, causal effects or an accuracy-improvement claim.

## Serving policy

1. Validate the configured artifact and requested horizon before reading records.
2. Capture one server cutoff. Use it for both weight and activity preparation.
3. Select only the owner's imported source, exact source timezone and trained lag.
   Imported activity is unavailable before server receipt. Current source dates
   and future dates remain outside the historical activity window.
4. Invoke the shared W and A formulas. The W history policy remains five dates in
   fourteen days and maximum staleness seven days.
5. Require at least one category mean with five observed days. This is an explicit
   application eligibility rule, not a newly optimized training parameter. It
   prevents a forecast being issued with all four activity means imputed.
6. If one to three means are missing, pass them unchanged to the artifact's fitted
   median imputer and disclose their names. Counts and genuine zeros are retained.
7. Combine features by exact name. The artifact determines WA order:
   W6, then four means, then four counts. Do not append the interleaved A8 vector.
8. Reconstruct weight as latest usable daily weight plus model delta and return
   the same latest weight as Persistence. No clipping is applied.

The shared cutoff is a feature availability boundary, not a guarantee of a
cross-query transaction snapshot or a complete historical audit trail. Current
measurement edits after cutoff retain the existing retry behavior. Source labels
and Fitbit-category compatibility remain declarations, not device verification.
Partial inputs can be less reliable; presence of a forecast is not evidence that
it improves on Persistence.

| Status | Code / reason |
| --- | --- |
| 401 | Authentication required. |
| 409 | `research_snapshot_changed_retry` |
| 422 | `unsupported_forecast_horizon`, `research_weight_history_required` or `research_activity_history_required` |
| 422 | Invalid JSON fields, whitespace-only source name or forbidden owner/cutoff fields. |
| 503 | `research_activity_model_not_configured`, `research_activity_model_unavailable` or `research_activity_forecast_unavailable` |

## Verification

Unit/contract tests fit small synthetic models solely to verify code paths, not
PMData accuracy. They check exact prediction parity, WA ordering, a shared cutoff,
local dates, trained lag, missingness disclosure, source/owner separation, serving
gates, loader behavior and HTTP contracts. PostgreSQL integration tests exercise
real authenticated CSV import, stored activity, stored weights and model inference
with an explicitly synthetic test artifact. They use only the isolated test DB.

Local broad regression excludes two export-verifier tests because the supplied
backend ZIP does not contain their existing script
`scripts/verify_pmdata_research_export.py`. Those tests should run normally in the
complete project; no test or research script was removed or modified by this step.
