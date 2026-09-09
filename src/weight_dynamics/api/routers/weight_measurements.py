from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile, status
from pydantic import AwareDatetime

from weight_dynamics.api.dependencies import (
    CurrentUser,
    DatabaseSession,
)
from weight_dynamics.schemas import (
    WeightMeasurementCreate,
    WeightMeasurementCsvImportResponse,
    WeightMeasurementListResponse,
    WeightMeasurementResponse,
    WeightMeasurementUpdate,
)
from weight_dynamics.services import (
    InvalidMeasurementDateRangeError,
    InvalidWeightMeasurementCsvError,
    WeightMeasurementAlreadyExistsError,
    WeightMeasurementCsvExportService,
    WeightMeasurementCsvExportTooLargeError,
    WeightMeasurementCsvImportService,
    WeightMeasurementCsvTooLargeError,
    WeightMeasurementNotFoundError,
    WeightMeasurementService,
)
from weight_dynamics.services.weight_measurement_csv import (
    MAX_CSV_FILE_SIZE_BYTES,
)

router = APIRouter(
    prefix="/weight-measurements",
    tags=["Weight Measurements"],
)


@router.post(
    "",
    response_model=WeightMeasurementResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: {
            "description": ("The user already has a measurement at this time."),
        },
    },
    summary="Create a weight measurement",
)
def create_weight_measurement(
    request: WeightMeasurementCreate,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> WeightMeasurementResponse:
    """Create a manually entered measurement for the current user."""

    try:
        measurement = WeightMeasurementService(session).create(
            current_user.id,
            request,
        )
    except WeightMeasurementAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=("A weight measurement already exists at this time."),
        ) from exc

    return WeightMeasurementResponse.model_validate(measurement)


@router.post(
    "/import/csv",
    response_model=WeightMeasurementCsvImportResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: {
            "description": ("The CSV conflicts with an existing or repeated timestamp."),
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "description": "The uploaded CSV exceeds the size limit.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "The uploaded CSV is invalid.",
        },
    },
    summary="Import weight measurements from CSV",
)
def import_weight_measurements_csv(
    current_user: CurrentUser,
    session: DatabaseSession,
    file: Annotated[
        UploadFile,
        File(
            description=("UTF-8 CSV containing measured_at, weight_kg, and optional note columns."),
        ),
    ],
) -> WeightMeasurementCsvImportResponse:
    """Atomically import CSV measurements for the current user."""

    content = file.file.read(
        MAX_CSV_FILE_SIZE_BYTES + 1,
    )

    try:
        imported_count = WeightMeasurementCsvImportService(
            session,
        ).import_csv(
            current_user.id,
            content,
        )
    except WeightMeasurementCsvTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(f"CSV file cannot exceed {MAX_CSV_FILE_SIZE_BYTES} bytes."),
        ) from exc
    except InvalidWeightMeasurementCsvError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except WeightMeasurementAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=("A weight measurement already exists at this time."),
        ) from exc

    return WeightMeasurementCsvImportResponse(
        imported_count=imported_count,
    )


@router.get(
    "",
    response_model=WeightMeasurementListResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "The measurement date range is invalid.",
        },
    },
    summary="List weight measurements",
)
def list_weight_measurements(
    current_user: CurrentUser,
    session: DatabaseSession,
    measured_from: Annotated[
        AwareDatetime | None,
        Query(
            description=("Inclusive lower boundary with a timezone."),
        ),
    ] = None,
    measured_to: Annotated[
        AwareDatetime | None,
        Query(
            description=("Inclusive upper boundary with a timezone."),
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
) -> WeightMeasurementListResponse:
    """Return a filtered page of the current user's history."""

    try:
        measurements, total = WeightMeasurementService(session).list_measurements(
            current_user.id,
            measured_from=measured_from,
            measured_to=measured_to,
            limit=limit,
            offset=offset,
        )
    except InvalidMeasurementDateRangeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=("measured_from must not be after measured_to."),
        ) from exc

    return WeightMeasurementListResponse(
        items=measurements,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/latest",
    response_model=WeightMeasurementResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The user has no weight measurements.",
        },
    },
    summary="Get the latest weight measurement",
)
def get_latest_weight_measurement(
    current_user: CurrentUser,
    session: DatabaseSession,
) -> WeightMeasurementResponse:
    """Return the current user's most recent measurement."""

    measurement = WeightMeasurementService(session).get_latest(
        current_user.id,
    )

    if measurement is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No weight measurements found.",
        )

    return WeightMeasurementResponse.model_validate(measurement)


@router.get(
    "/export/csv",
    response_class=Response,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": ("The date range is invalid or the export is too large."),
        },
    },
    summary="Export weight measurements as CSV",
)
def export_weight_measurements_csv(
    current_user: CurrentUser,
    session: DatabaseSession,
    measured_from: Annotated[
        AwareDatetime | None,
        Query(
            description="Inclusive lower boundary with a timezone.",
        ),
    ] = None,
    measured_to: Annotated[
        AwareDatetime | None,
        Query(
            description="Inclusive upper boundary with a timezone.",
        ),
    ] = None,
) -> Response:
    """Export the current user's filtered history as a CSV attachment."""

    try:
        content = WeightMeasurementCsvExportService(session).export_csv(
            current_user.id,
            measured_from=measured_from,
            measured_to=measured_to,
        )
    except InvalidMeasurementDateRangeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="measured_from must not be after measured_to.",
        ) from exc
    except WeightMeasurementCsvExportTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Too many measurements to export. Narrow the date range.",
        ) from exc

    return Response(
        content=content,
        media_type="text/csv",
        headers={
            "Content-Disposition": ('attachment; filename="weight-measurements.csv"'),
            "Cache-Control": "no-store",
        },
    )


@router.get(
    "/{measurement_id}",
    response_model=WeightMeasurementResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The weight measurement was not found.",
        },
    },
    summary="Get a weight measurement",
)
def get_weight_measurement(
    measurement_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> WeightMeasurementResponse:
    """Return one measurement belonging to the current user."""

    try:
        measurement = WeightMeasurementService(session).get_measurement(
            current_user.id,
            measurement_id,
        )
    except WeightMeasurementNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Weight measurement not found.",
        ) from exc

    return WeightMeasurementResponse.model_validate(measurement)


@router.patch(
    "/{measurement_id}",
    response_model=WeightMeasurementResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The weight measurement was not found.",
        },
        status.HTTP_409_CONFLICT: {
            "description": ("The user already has a measurement at the new time."),
        },
    },
    summary="Update a weight measurement",
)
def update_weight_measurement(
    measurement_id: UUID,
    request: WeightMeasurementUpdate,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> WeightMeasurementResponse:
    """Partially update a measurement belonging to the current user."""

    try:
        measurement = WeightMeasurementService(session).update(
            current_user.id,
            measurement_id,
            request,
        )
    except WeightMeasurementNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Weight measurement not found.",
        ) from exc
    except WeightMeasurementAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A weight measurement already exists at this time.",
        ) from exc

    return WeightMeasurementResponse.model_validate(measurement)


@router.delete(
    "/{measurement_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The weight measurement was not found.",
        },
    },
    summary="Delete a weight measurement",
)
def delete_weight_measurement(
    measurement_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> None:
    """Delete a measurement belonging to the current user."""

    try:
        WeightMeasurementService(session).delete(
            current_user.id,
            measurement_id,
        )
    except WeightMeasurementNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Weight measurement not found.",
        ) from exc
