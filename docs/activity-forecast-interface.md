# Activity import, preview and WA forecast interface

## Installed files and scope

The forecast selector now includes the PMData weight-plus-activity mode. The
existing W and synthetic-demo components remain unchanged. The application passes
the current profile timezone into the new panel. No API, database migration,
dependency, package manifest or model artifact is changed by this step.

The panel supports:
- Authenticated CSV upload with explicit source timezone and a 2 MiB client limit.
- Automatic source name/kind selection from the validated server import receipt.
- Manual selection of a previously imported source.
- A lag-one, seven-calendar-day preview with means and per-category observed counts.
- A seven-day WA forecast and side-by-side Persistence comparison.
- Clear synthetic-input labels, partial-observation notices and typed API errors.
- A downloadable, explicitly synthetic eight-day example for a separate demo account.

## Source and date policy

Source name, kind and timezone are exact selectors. The upload does not rewrite
the CSV's source labels. The timezone field describes the source calendar dates;
it is not a conversion tool. For a forecast it must match the profile timezone,
because the API prepares both W and A in that timezone. Aliases such as UTC and
Etc/UTC are not silently combined. Wrong timezone selection must be corrected at
the data source/profile level, not relabelled merely to enable a button.

Preview requires no prediction and never writes records. A missing mean is shown
as an em dash; genuine zero minutes is displayed numerically. The coverage badge
counts available means, not seven-day completeness. One mean needs at least five
observations. A forecast requires a validated preview with at least one ready
mean. The backend rechecks history at forecast time and remains authoritative.
After forecasting, the displayed activity context comes from that forecast
response, not the earlier preview.

Changing source name, type, timezone or selected file clears the old preview and
forecast and aborts pending reads. Request identities are checked after asynchronous
response/body handling. Unmounting or switching modes aborts the client request.
A confirmed upload is labelled as such only after its receipt has passed schema
checks. A timeout, lost connection or invalid receipt is treated as an unknown
import outcome: the user is asked to inspect the source before retrying. Client
abort does not imply server rollback. Existing duplicate-date protection remains
the server's responsibility.

## Demonstration CSV

The downloadable example contains eight completed local-calendar dates, one
missing light-activity value and genuine zeros. All rows are tagged
synthetic_demo / activity_demo_v1 / synthetic. The generation timestamp is an
explicit synthetic availability declaration; the server assigns import receipt
separately.

Use a separate demo account. Importing occupies those dates; this screen cannot
overwrite or delete them. The example contains no weight records and cannot
bypass the requirement for five recent weight dates. It is not a clinical
dataset, a model-training dataset or an evaluation of predictive accuracy.

## Checks

Run from apps/web after copying the files:

```powershell
npm.cmd run build
npm.cmd run lint
node .\scripts\check-activity-forecast.mjs
```

The last command uses the already installed TypeScript compiler and Node built-ins.
It compiles the pure response-checking module into a fresh temporary directory,
runs 19 contract checks and removes that temporary directory. It adds no package
dependency and does not contact the API or change user records.

The checks include source binding, date windows, reconstruction arithmetic,
missing versus zero values, count thresholds, synthetic import declarations,
malformed responses and the generated example. Build and lint are also checked.
A real-browser render could not be performed in the authoring environment because
Chromium's required system sockets were unavailable. Responsive layout and the
complete interactive flow therefore still need manual browser review.

## Manual review

1. Restart the API with WEIGHT_AI_RESEARCH_ACTIVITY_MODEL_ARTIFACT_PATH pointing
   to the trusted v13 WA.joblib. Keep existing W/demo settings if needed.
2. Open the Forecast section and choose the weight-plus-activity option.
3. In a separate demo account, select the actual source timezone matching its
   profile, open CSV import, and download the synthetic example from format help.
4. Select that downloaded CSV and upload it. Check the confirmed day count and
   automatic synthetic source label.
5. Preview the source. Check zero versus missing values and per-category counts.
6. With five recent weight dates, calculate WA and compare its number with
   Persistence. This verifies wiring, not accuracy.
7. Change the source name: the old preview and forecast should immediately clear.
8. Check a narrow screen and keyboard focus. No whole-page horizontal scrolling
   should occur; only the long CSV header may scroll inside its own block.

If no model is configured, the UI reports that state. Insufficient weight history,
insufficient matching activity, duplicate dates, oversized CSV and expired sessions
have distinct handling. No feature effects, causal interpretation, SHAP or
prediction interval is invented by the interface.
