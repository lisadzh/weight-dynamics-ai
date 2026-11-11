# Imported activity: application-to-research adapter and read-only API preview

## Scope

The imported activity tables now have a reader, an immutable snapshot adapter and
a read-only feature preview endpoint. They reuse the existing
`build_research_activity_features` formulas. This step neither trains nor selects
a model, changes a weight forecast, imports another file, or writes database data
during preview. No migration is required after revision `614d71c421fe`.

## Availability and calendar policy

- Application knowledge begins no earlier than server `received_at`, even if the
  CSV declares an earlier timestamp. The effective value is the maximum of receipt
  and declared availability; comparison to cutoff is inclusive.
- The endpoint captures the server UTC clock once. A client cannot select an
  earlier cutoff through this endpoint.
- Calendar windows are computed in the explicitly requested source timezone.
  Lag 1 is origin-7 through origin-1; lag 2 is origin-8 through origin-2.
- A daily total has no intraday history. A stored date is never converted to
  another zone or split across dates. Source timezone strings must match exactly;
  for example, `UTC` and `Etc/UTC` are not silently merged.
- The query selects one source kind AND one exact source name. Its default is
  `wearable_export`; using `synthetic_demo` requires explicit selection. Different
  names and kinds are excluded, rather than chosen automatically.
- Only the authenticated user's records are queried. Both the batch and the day
  must have that owner. The adapter also rejects a foreign owner in its input.
- Eligible duplicate dates are rejected. No averaging of duplicate daily totals,
  automatic source reconciliation, or manual `active_minutes` substitution occurs.

A category's zero is an observed value. SQL NULL stays absent. At least five
observed days in the selected seven-day window are needed for a category mean;
otherwise the mean is null and its observed-day count is retained. The named
mapping preserves all eight feature names. This avoids confusing the interleaved
activity mean/count order with the research WA artifact's different input order.

## Endpoint

`GET /api/v1/activity-imports/features/preview`

| Parameter | Requirement |
| --- | --- |
| `source_name` | Required, exact source name from the uploaded CSV (1..120 characters). |
| `timezone_name` | Required, exact IANA timezone stored with the import. |
| `source_kind` | `wearable_export` by default; `synthetic_demo` must be explicit. |
| `lag_days` | Integer 1 by default; supported values are 1 and 2. |

The response includes the UTC cutoff, the calendar window, source selection,
eligible batch IDs, distinct observed-day count, all eight named numeric features
and `has_complete_means`. That flag describes observation coverage only: it does
not certify source quality, model applicability or predictive accuracy. No
matching rows is HTTP 200 with null means, zero counts and no batch IDs; it is not
a successful weight forecast. Authentication failure is 401, invalid parameters
422, and inconsistent stored snapshot data 503.

## Verification

The pure adapter tests cover both lags, exact shared-formula parity, receipt
boundaries, missing versus zero values, source isolation, local dates and DST.
Contract tests use the real adapter and shared formulas but substitute repository
results and authenticated identity. The PostgreSQL integration tests import a
synthetic CSV through the real authenticated API, then preview it and verify
ownership, source, timezone, historical receipt and window filtering.

Run from the project root after installing the files:

```powershell
& .\.venv\Scripts\python.exe -m ruff check .\src .\tests
docker compose --profile test up -d --wait db-test
& .\.venv\Scripts\python.exe -m pytest tests/data_preparation/test_application_research_activity.py tests/api/test_research_activity_preview_contract.py tests/integration/test_research_activity_preview_integration.py tests/db/test_activity_import.py tests/integration/test_activity_import_api.py -q
```

The integration fixture uses the isolated test database. An imported original file
is not required: the integration test constructs synthetic, explicitly labelled
content. Import receipt is assigned at the time the file reaches the application.

## Limits and next connection

Source names and availability bases remain declarations, not device
authentication. Device compatibility with Fitbit categories is not established by
the CSV label. This adapter is suitable for a labelled research preview; a later
forecast path must explicitly choose and disclose its source policy. Existing
W-only and synthetic-demo weight forecasts are unchanged.

Deleted accounts and deleted database rows cannot be reconstructed from current
state. This is not a complete event-sourced audit history. The read query and
shared formulas provide application timestamp consistency, not causal evidence or
proof that activity improves a person's weight forecast.
