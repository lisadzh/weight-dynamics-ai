from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status

from weight_dynamics.api.dependencies import (
    CurrentUser,
    DatabaseSession,
)
from weight_dynamics.db.models import User
from weight_dynamics.schemas import (
    DailyHealthRecordCreate,
    DailyHealthRecordListResponse,
    DailyHealthRecordResponse,
    DailyHealthRecordUpdate,
)
from weight_dynamics.services import (
    DailyHealthRecordAlreadyExistsError,
    DailyHealthRecordDateInFutureError,
    DailyHealthRecordNotFoundError,
    DailyHealthRecordObservationRequiredError,
    DailyHealthRecordService,
    InvalidDailyHealthRecordDateRangeError,
)

router = APIRouter(
    prefix="/daily-health-records",
    tags=["Daily Health Records"],
)


def _timezone_name_for_user(user: User) -> str:
    """Return the profile timezone or UTC when no profile exists."""

    if user.profile is None:
        return "UTC"

    return user.profile.timezone


@router.post(
    "",
    response_model=DailyHealthRecordResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: {
            "description": ("The user already has a daily health record for this date."),
        },
    },
    summary="Create a daily health record",
)
def create_daily_health_record(
    request: DailyHealthRecordCreate,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> DailyHealthRecordResponse:
    """Create a manually entered daily record for the current user."""

    try:
        record = DailyHealthRecordService(session).create(
            current_user.id,
            request,
            timezone_name=_timezone_name_for_user(current_user),
        )
    except DailyHealthRecordDateInFutureError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=("Record date cannot be in the future for the user's timezone."),
        ) from exc
    except DailyHealthRecordAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A daily health record already exists for this date.",
        ) from exc

    return DailyHealthRecordResponse.model_validate(record)


@router.get(
    "",
    response_model=DailyHealthRecordListResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "The daily health record date range is invalid.",
        },
    },
    summary="List daily health records",
)
def list_daily_health_records(
    current_user: CurrentUser,
    session: DatabaseSession,
    recorded_from: Annotated[
        date | None,
        Query(
            description="Inclusive lower calendar-date boundary.",
        ),
    ] = None,
    recorded_to: Annotated[
        date | None,
        Query(
            description="Inclusive upper calendar-date boundary.",
        ),
    ] = None,
    limit: Annotated[
        int,
        Query(ge=1, le=500),
    ] = 100,
    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,
) -> DailyHealthRecordListResponse:
    """Return a filtered page of the current user's daily records."""

    try:
        records, total = DailyHealthRecordService(session).list_records(
            current_user.id,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
            limit=limit,
            offset=offset,
        )
    except InvalidDailyHealthRecordDateRangeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="recorded_from must not be after recorded_to.",
        ) from exc

    return DailyHealthRecordListResponse(
        items=records,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/latest",
    response_model=DailyHealthRecordResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The user has no daily health records.",
        },
    },
    summary="Get the latest daily health record",
)
def get_latest_daily_health_record(
    current_user: CurrentUser,
    session: DatabaseSession,
) -> DailyHealthRecordResponse:
    """Return the current user's most recent daily record."""

    record = DailyHealthRecordService(session).get_latest(
        current_user.id,
    )

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No daily health records found.",
        )

    return DailyHealthRecordResponse.model_validate(record)


@router.get(
    "/{record_id}",
    response_model=DailyHealthRecordResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The daily health record was not found.",
        },
    },
    summary="Get a daily health record",
)
def get_daily_health_record(
    record_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> DailyHealthRecordResponse:
    """Return one daily record belonging to the current user."""

    try:
        record = DailyHealthRecordService(session).get_record(
            current_user.id,
            record_id,
        )
    except DailyHealthRecordNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Daily health record not found.",
        ) from exc

    return DailyHealthRecordResponse.model_validate(record)


@router.patch(
    "/{record_id}",
    response_model=DailyHealthRecordResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The daily health record was not found.",
        },
        status.HTTP_409_CONFLICT: {
            "description": ("The user already has a daily health record for the new date."),
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": ("The update would remove every health observation."),
        },
    },
    summary="Update a daily health record",
)
def update_daily_health_record(
    record_id: UUID,
    request: DailyHealthRecordUpdate,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> DailyHealthRecordResponse:
    """Partially update a daily record belonging to the current user."""

    try:
        record = DailyHealthRecordService(session).update(
            current_user.id,
            record_id,
            request,
            timezone_name=_timezone_name_for_user(current_user),
        )
    except DailyHealthRecordDateInFutureError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=("Record date cannot be in the future for the user's timezone."),
        ) from exc
    except DailyHealthRecordNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Daily health record not found.",
        ) from exc
    except DailyHealthRecordAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A daily health record already exists for this date.",
        ) from exc
    except DailyHealthRecordObservationRequiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one health observation is required.",
        ) from exc

    return DailyHealthRecordResponse.model_validate(record)


@router.delete(
    "/{record_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The daily health record was not found.",
        },
    },
    summary="Delete a daily health record",
)
def delete_daily_health_record(
    record_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> None:
    """Delete a daily record belonging to the current user."""

    try:
        DailyHealthRecordService(session).delete(
            current_user.id,
            record_id,
        )
    except DailyHealthRecordNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Daily health record not found.",
        ) from exc
