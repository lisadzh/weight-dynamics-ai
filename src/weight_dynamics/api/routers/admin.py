"""Operator-only account management. Administrator roles are managed offline."""

import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, EmailStr, StrictBool
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from weight_dynamics.api.dependencies import CurrentUser, DatabaseSession
from weight_dynamics.db.models import DailyHealthRecord, User, WeightMeasurement
from weight_dynamics.schemas import UserRegisterRequest, UserResponse
from weight_dynamics.schemas.daily_health_record import DailyHealthRecordListResponse
from weight_dynamics.schemas.weight_measurement import WeightMeasurementListResponse
from weight_dynamics.services.auth import AuthService, EmailAlreadyRegisteredError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["Administration"])
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


def require_admin(user: CurrentUser) -> User:
    if not user.is_admin:
        raise HTTPException(403, "Administrator access required.")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


class AdminAccount(UserResponse):
    is_admin: bool


class AccountPage(BaseModel):
    items: list[AdminAccount]
    total: int
    limit: int
    offset: int


class CreateAccount(UserRegisterRequest):
    model_config = ConfigDict(extra="forbid")


class UpdateAccount(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr | None = None
    is_active: StrictBool | None = None


def selected_user(session: DatabaseSession, user_id: UUID, *, lock: bool = False) -> User:
    statement = select(User).where(User.id == user_id)
    if lock:
        statement = statement.with_for_update()
    user = session.scalar(statement)
    if user is None:
        raise HTTPException(404, "User not found.")
    return user


@router.get("/users", response_model=AccountPage)
def list_users(
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
    limit: Limit = 25,
    offset: Offset = 0,
    q: Annotated[str, Query(max_length=100)] = "",
):
    response.headers["Cache-Control"] = "no-store"
    filter_by = User.email.contains(q.strip().lower(), autoescape=True) if q.strip() else True
    users = session.scalars(
        select(User)
        .where(filter_by)
        .options(selectinload(User.profile))
        .order_by(User.created_at.desc(), User.id)
        .offset(offset)
        .limit(limit)
    ).all()
    return AccountPage(
        items=[AdminAccount.model_validate(user) for user in users],
        total=session.scalar(select(func.count()).select_from(User).where(filter_by)) or 0,
        limit=limit,
        offset=offset,
    )


@router.post("/users", response_model=AdminAccount, status_code=201)
def create_user(
    body: CreateAccount, response: Response, session: DatabaseSession, admin: AdminUser
):
    response.headers["Cache-Control"] = "no-store"
    try:
        created = AuthService(session).register(body)
    except EmailAlreadyRegisteredError as exc:
        raise HTTPException(409, "Email is already registered.") from exc
    logger.info("admin_account_created actor=%s target=%s", admin.id, created.id)
    return created


@router.patch("/users/{user_id}", response_model=AdminAccount)
def update_user(
    user_id: UUID,
    body: UpdateAccount,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
):
    response.headers["Cache-Control"] = "no-store"
    if not body.model_fields_set or any(
        getattr(body, name) is None for name in body.model_fields_set
    ):
        raise HTTPException(422, "Provide a non-null email or account status.")
    user = selected_user(session, user_id, lock=True)
    if user.is_admin:
        raise HTTPException(409, "Administrator accounts are managed offline.")
    before_access = (user.email, user.is_active)
    if body.email is not None:
        email = str(body.email).lower()
        if session.scalar(select(User.id).where(User.email == email, User.id != user.id)):
            raise HTTPException(409, "Email is already registered.")
        user.email = email
    if body.is_active is not None:
        user.is_active = body.is_active
    changed = (user.email, user.is_active) != before_access
    if changed:
        user.access_token_version += 1
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        if not AuthService._is_email_unique_violation(exc):
            raise
        raise HTTPException(409, "Email is already registered.") from exc
    if changed:
        logger.info("admin_account_updated actor=%s target=%s", admin.id, user.id)
    return user


@router.get("/users/{user_id}/weight-measurements", response_model=WeightMeasurementListResponse)
def read_weights(
    user_id: UUID,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
    limit: Limit = 25,
    offset: Offset = 0,
):
    response.headers["Cache-Control"] = "no-store"
    selected_user(session, user_id)
    logger.info("admin_weight_history_read actor=%s target=%s", admin.id, user_id)
    scope = WeightMeasurement.user_id == user_id
    items = session.scalars(
        select(WeightMeasurement)
        .where(scope)
        .order_by(WeightMeasurement.measured_at.desc(), WeightMeasurement.id)
        .offset(offset)
        .limit(limit)
    ).all()
    return dict(
        items=items,
        total=session.scalar(select(func.count()).select_from(WeightMeasurement).where(scope)),
        limit=limit,
        offset=offset,
    )


@router.get("/users/{user_id}/daily-health-records", response_model=DailyHealthRecordListResponse)
def read_diary(
    user_id: UUID,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
    limit: Limit = 25,
    offset: Offset = 0,
):
    response.headers["Cache-Control"] = "no-store"
    selected_user(session, user_id)
    logger.info("admin_diary_read actor=%s target=%s", admin.id, user_id)
    scope = DailyHealthRecord.user_id == user_id
    items = session.scalars(
        select(DailyHealthRecord)
        .where(scope)
        .order_by(DailyHealthRecord.record_date.desc(), DailyHealthRecord.id)
        .offset(offset)
        .limit(limit)
    ).all()
    return dict(
        items=items,
        total=session.scalar(select(func.count()).select_from(DailyHealthRecord).where(scope)),
        limit=limit,
        offset=offset,
    )
