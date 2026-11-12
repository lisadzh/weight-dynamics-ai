from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Response

from weight_dynamics.api.dependencies import CurrentUser, DatabaseSession
from weight_dynamics.data_preparation.application_research_weight import (
    ResearchWeightSnapshotUnavailableError,
)
from weight_dynamics.repositories.support_settings import SupportAccountUnavailableError
from weight_dynamics.schemas.support import (
    SupportCardResponse,
    SupportHideRequest,
    SupportPreferencesResponse,
    SupportPreferencesUpdate,
    SupportViewRequest,
    SupportViewResponse,
)
from weight_dynamics.services.support import SupportService, SupportStateConflictError
from weight_dynamics.services.support_tokens import InvalidSupportOfferError

router = APIRouter(prefix="/support", tags=["Support"])


def no_cache(response: Response):
    response.headers["Cache-Control"] = "no-store"


def mapped_error(exc):
    if isinstance(exc, SupportAccountUnavailableError):
        return HTTPException(
            status_code=401, detail="Account unavailable.", headers={"Cache-Control": "no-store"}
        )
    if isinstance(
        exc,
        (
            SupportStateConflictError,
            InvalidSupportOfferError,
            ResearchWeightSnapshotUnavailableError,
        ),
    ):
        return HTTPException(
            status_code=409,
            detail={"code": "support_refresh_required"},
            headers={"Cache-Control": "no-store"},
        )
    return HTTPException(
        status_code=503,
        detail={"code": "support_unavailable"},
        headers={"Cache-Control": "no-store"},
    )


@router.get("/preferences", response_model=SupportPreferencesResponse)
def preferences(current_user: CurrentUser, session: DatabaseSession, response: Response):
    no_cache(response)
    try:
        return SupportService(session).preferences(current_user.id)
    except ValueError as exc:
        raise mapped_error(exc) from exc


@router.patch("/preferences", response_model=SupportPreferencesResponse)
def change_preferences(
    request: SupportPreferencesUpdate,
    current_user: CurrentUser,
    session: DatabaseSession,
    response: Response,
):
    no_cache(response)
    try:
        return SupportService(session).update_preferences(
            current_user.id,
            revision=request.revision,
            enabled=request.enabled,
            reset_hidden=request.reset_hidden,
        )
    except ValueError as exc:
        raise mapped_error(exc) from exc


@router.post("/hidden-tips", response_model=SupportPreferencesResponse)
def hide(
    request: SupportHideRequest,
    current_user: CurrentUser,
    session: DatabaseSession,
    response: Response,
):
    no_cache(response)
    try:
        return SupportService(session).hide(
            current_user.id, tip_id=request.tip_id, revision=request.revision
        )
    except ValueError as exc:
        raise mapped_error(exc) from exc


@router.get("/card", response_model=SupportCardResponse)
def card(
    current_user: CurrentUser,
    session: DatabaseSession,
    response: Response,
    source_name: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
    source_kind: Literal["wearable_export", "synthetic_demo"] = "wearable_export",
):
    no_cache(response)
    if source_name is not None and not source_name.strip():
        raise HTTPException(status_code=422, detail="Activity source name is required.")
    try:
        return SupportService(session).card(
            current_user.id,
            timezone_name=current_user.profile.timezone if current_user.profile else "UTC",
            source_name=source_name,
            source_kind=source_kind if source_name is not None else None,
        )
    except ValueError as exc:
        raise mapped_error(exc) from exc


@router.post("/views", response_model=SupportViewResponse)
def confirm(
    request: SupportViewRequest,
    current_user: CurrentUser,
    session: DatabaseSession,
    response: Response,
):
    no_cache(response)
    try:
        return SupportService(session).confirm_view(
            current_user.id,
            offer_token=request.offer_token,
            timezone_name=current_user.profile.timezone if current_user.profile else "UTC",
        )
    except ValueError as exc:
        raise mapped_error(exc) from exc
