# Activity CSV storage

This step moves the existing activity CSV format from preview into persistent storage.
The preview CLI still works without a database. The two activity tables do not change
manual daily records or either forecast endpoint.

## API

Authenticated users can send a multipart request to
`POST /api/v1/activity-imports/csv` with fields `file` and `timezone_name`.
The timezone is the IANA zone in which the file's calendar dates were defined (for
example, `Europe/Kyiv`). The owner comes from the access token. The upload accepts
the existing nine-column format and limits the file payload to 2 MiB.

A successful response is HTTP 201 and includes the batch ID, source kind and name,
SHA-256 of the uploaded bytes, the declared basis for availability, the source
timezone, server receipt time, and day count. Read the metadata at
`GET /api/v1/activity-imports/{import_id}`. Another account receives HTTP 404.
The upload does not retain the original file or filename as an application record.

| Response | Meaning |
| --- | --- |
| 401 | Authentication required. |
| 409 | At least one date already exists for the same user. No part of the file is saved. |
| 413 | The CSV exceeds the file size limit. |
| 422 | Invalid CSV or timezone, or the CSV declares availability later than server receipt. |

One user can store one imported record per calendar date. The API has no overwrite
or merge mode. Different accounts may import the same dates. A composite foreign
key ensures each day has the same owner as its batch, even at database level.
Deleting a user cascades to the associated batches and days.

## Time and provenance

The CSV's `available_at` is stored on each day as a declaration. The server records
`received_at` independently. For any future reconstruction of application
features, treat the day as unavailable before `received_at`; do not use the CSV to
backdate application knowledge. The source name and availability basis are also
declarations. The hash identifies the exact bytes and does not authenticate a
wearable device. Absent category values are SQL NULL; a reported zero is stored as
zero. Keep synthetic data tagged and separate when constructing a real forecast.
Future serving code must check timezone and source compatibility before combining
batches. These safeguards do not show that activity improves predictions.

## Verification

From the project root, check that `alembic heads` reports only
`614d71c421fe (head)`. Its parent is `84bf95b35876`. Then run the storage tests and
the integration tests on the isolated PostgreSQL service, which the integration
fixture migrates. Do not point that fixture to the application database.

```powershell
docker compose --profile test up -d --wait db-test
& .\.venv\Scripts\python.exe -m pytest tests/db/test_activity_import.py tests/integration/test_activity_import_api.py -q
```

After the isolated tests pass, the application development database can be
upgraded using the project's normal `alembic upgrade head` command. The migration
only creates the new tables. Downgrading it drops their data.
