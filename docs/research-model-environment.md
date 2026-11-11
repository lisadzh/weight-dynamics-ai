# Persistent research model configuration

Run from the project root:

```powershell
& .\.venv\Scripts\python.exe .\scripts\configure_research_models.py
```

The script locates the existing root .env and trusted local
reports/generated/pmdata/artifact_export_v13/W.joblib and WA.joblib.
It loads both through the existing artifact validation and serving gates, and
expects the current seven-day models with activity lag one.

Only WEIGHT_AI_RESEARCH_MODEL_ARTIFACT_PATH and
WEIGHT_AI_RESEARCH_ACTIVITY_MODEL_ARTIFACT_PATH are changed. Other dotenv
bindings, including multiline values and comments, are retained. Existing model
assignments are rewritten canonically, including removal of comments on those
two assignments. Duplicate target keys or invalid dotenv syntax stop the edit.
The file must already be untracked and ignored by Git.

A temporary candidate is validated with model-path shell overrides removed in
the CLI child process. The current shell is unaffected. The script detects a
changed source file before atomically replacing it, preserves its basic file
mode and UTF-8 BOM if present, removes its temporary candidate and prints no
dotenv values or exception details. Do not edit .env while it is running.
A second run is idempotent.

The paths are absolute and machine-local. Moving the project or replacing its
model files requires rerunning configuration. No secrets, .env file or model
artifact belongs in the deliverable ZIP or in Git.

After success, close the old API process and start a new one from the project
root. Existing environment variables in a terminal can still override .env.
To verify file-based settings in that terminal, clear only the two old overrides:

```powershell
Remove-Item Env:WEIGHT_AI_RESEARCH_MODEL_ARTIFACT_PATH -ErrorAction SilentlyContinue
Remove-Item Env:WEIGHT_AI_RESEARCH_ACTIVITY_MODEL_ARTIFACT_PATH -ErrorAction SilentlyContinue

& .\.venv\Scripts\python.exe -c "from weight_dynamics.api.dependencies import get_research_weight_forecast_artifact; from weight_dynamics.api.research_activity_dependencies import get_research_activity_artifact; w=get_research_weight_forecast_artifact(); a=get_research_activity_artifact(); print(w.contract.feature_group, a.contract.feature_group, a.contract.horizon_days, a.contract.activity_lag_days)"
```

Expected declaration: W WA 7 1. This checks loading, not prediction accuracy.
The previous demo model setting is unchanged.

This step also includes the isolated support_rules_v1 policy and its evidence
protocol. It does not add support cards to the interface, persist preferences,
send notifications or collect student responses yet.
