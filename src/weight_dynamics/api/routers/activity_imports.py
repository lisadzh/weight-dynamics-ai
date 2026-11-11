import csv
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from pydantic import AwareDatetime, BaseModel, ConfigDict

from weight_dynamics.api.dependencies import CurrentUser, DatabaseSession
from weight_dynamics.data_preparation.activity_csv import read_activity_csv
from weight_dynamics.schemas.research_activity_preview import (
    ResearchActivityPreviewResponse,
    ResearchActivityValues,
)
from weight_dynamics.services.activity_import import (
    ActivityDateConflictError,
    ActivityImportInvalidError,
    ActivityImportService,
)
from weight_dynamics.services.research_activity_preview import ResearchActivityPreviewService

router = APIRouter(prefix="/activity-imports", tags=["Activity Imports"])
MAX_ACTIVITY_UPLOAD_BYTES = 2 * 1024 * 1024


class ActivityImportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    source_kind: Literal["wearable_export", "synthetic_demo"]
    source_name: str
    source_sha256: str
    availability_basis: Literal["recorded", "import_receipt", "synthetic"]
    timezone_name: str
    received_at: AwareDatetime
    source_rows: int


@router.post("/csv", response_model=ActivityImportResponse, status_code=status.HTTP_201_CREATED)
def upload_activity_csv(
    current_user: CurrentUser,
    session: DatabaseSession,
    file: Annotated[UploadFile, File(description="Validated activity CSV, UTF-8.")],
    timezone_name: Annotated[
        str,
        Form(min_length=1, max_length=64, description="IANA time zone of the CSV dates."),
    ],
) -> ActivityImportResponse:
    """Import one file for the signed-in account without replacing existing days."""
    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid source timezone.") from exc

    content = file.file.read(MAX_ACTIVITY_UPLOAD_BYTES + 1)
    received_at = datetime.now(UTC)
    if len(content) > MAX_ACTIVITY_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Activity CSV cannot exceed 2 MiB.")

    # The shared preview reader accepts a Path. Never use the uploaded filename.
    with TemporaryDirectory(prefix="weight-ai-activity-") as tmp:
        path = Path(tmp) / "activity.csv"
        path.write_bytes(content)
        try:
            bundle = read_activity_csv(
                path, subject_id=str(current_user.id), timezone_name=timezone_name
            )
        except (ValueError, csv.Error, OverflowError) as exc:
            raise HTTPException(status_code=422, detail="Invalid activity CSV.") from exc

    try:
        batch = ActivityImportService(session).save(
            current_user.id, bundle, received_at=received_at
        )
    except ActivityImportInvalidError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ActivityDateConflictError as exc:
        raise HTTPException(
            status_code=409, detail="An activity date is already imported."
        ) from exc
    return ActivityImportResponse.model_validate(batch)


@router.get("/features/preview", response_model=ResearchActivityPreviewResponse)
def preview_activity_features(
    current_user: CurrentUser,
    session: DatabaseSession,
    source_name: Annotated[str, Query(min_length=1, max_length=120)],
    timezone_name: Annotated[str, Query(min_length=1, max_length=64)],
    source_kind: Literal["wearable_export", "synthetic_demo"] = "wearable_export",
    lag_days: Annotated[int, Query(ge=1, le=2)] = 1,
) -> ResearchActivityPreviewResponse:
    """Preview the signed-in user's source-specific features without predicting weight."""
    if not source_name.strip():
        raise HTTPException(status_code=422, detail="Activity source name is required.")
    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid source timezone.") from exc

    cutoff = datetime.now(UTC)
    try:
        result = ResearchActivityPreviewService(session).preview(
            current_user.id,
            cutoff=cutoff,
            timezone_name=timezone_name,
            source_kind=source_kind,
            source_name=source_name,
            lag_days=lag_days,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=503, detail="Stored activity cannot be used for this preview."
        ) from exc
    values = result.numeric_values()
    return ResearchActivityPreviewResponse(
        cutoff=result.cutoff,
        timezone_name=result.timezone_name,
        source_kind=result.source_kind,
        source_name=result.source_name,
        lag_days=result.features.lag_days,
        window_start=result.window_start,
        window_end=result.window_end,
        used_import_ids=list(result.used_import_ids),
        observed_calendar_days=result.observed_calendar_days,
        has_complete_means=all(
            value is not None for name, value in values.items() if "_mean_" in name
        ),
        features=ResearchActivityValues.model_validate(values),
    )


@router.get("/{import_id}", response_model=ActivityImportResponse)
def get_activity_import(
    import_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> ActivityImportResponse:
    """Read metadata for a batch belonging to the signed-in account."""
    batch = ActivityImportService(session).get(current_user.id, import_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Activity import not found.")
    return ActivityImportResponse.model_validate(batch)
