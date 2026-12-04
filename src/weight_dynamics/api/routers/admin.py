"""Operator-only account management. Administrator roles are managed offline."""

import logging
from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr, StrictBool, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from weight_dynamics.api.dependencies import CurrentUser, DatabaseSession
from weight_dynamics.api.routers import daily_health_records as diary
from weight_dynamics.api.routers import users
from weight_dynamics.api.routers import weight_measurements as weights
from weight_dynamics.api.routers.activity_imports import ActivityImportResponse, upload_activity_csv
from weight_dynamics.core.security import hash_password
from weight_dynamics.db.models import (
    ActivityImport,
    ActivityImportDay,
    DailyHealthRecord,
    User,
    WeightMeasurement,
)
from weight_dynamics.schemas import (
    UserProfileResponse,
    UserProfileUpdate,
    UserRegisterRequest,
    UserResponse,
)
from weight_dynamics.schemas.daily_health_record import (
    DailyHealthRecordCreate,
    DailyHealthRecordListResponse,
    DailyHealthRecordResponse,
    DailyHealthRecordUpdate,
)
from weight_dynamics.schemas.weight_measurement import (
    WeightMeasurementCreate,
    WeightMeasurementListResponse,
    WeightMeasurementResponse,
    WeightMeasurementUpdate,
)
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
    password: SecretStr | None = Field(default=None, min_length=12, max_length=128)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: SecretStr | None) -> SecretStr | None:
        return UserRegisterRequest.validate_password(value) if value is not None else None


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
        raise HTTPException(422, "Provide a non-null email, password or account status.")
    user = selected_user(session, user_id, lock=True)
    protect_admin(user)
    before_access = (user.email, user.is_active)
    if body.email is not None:
        email = str(body.email).lower()
        if session.scalar(select(User.id).where(User.email == email, User.id != user.id)):
            raise HTTPException(409, "Email is already registered.")
        user.email = email
    if body.is_active is not None:
        user.is_active = body.is_active
    if body.password is not None:
        user.password_hash = hash_password(body.password.get_secret_value())
    changed = (user.email, user.is_active) != before_access or body.password is not None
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


class AdminAccess(BaseModel):
    is_admin: bool


@router.get("/access", response_model=AdminAccess)
def admin_access(response: Response, user: CurrentUser):
    response.headers["Cache-Control"] = "no-store"
    return AdminAccess(is_admin=user.is_admin)


class DeleteAccount(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm_email: EmailStr


class ImportsPage(BaseModel):
    items: list[ActivityImportResponse]
    total: int
    limit: int
    offset: int


def protect_admin(user: User) -> None:
    if user.is_admin:
        raise HTTPException(409, "Administrator accounts are managed offline.")


def editable_user(session: DatabaseSession, user_id: UUID, response: Response) -> User:
    response.headers["Cache-Control"] = "no-store"
    user = selected_user(session, user_id, lock=True)
    protect_admin(user)
    return user


def log_change(kind: str, admin: User, target: User, record_id: UUID | None = None):
    logger.info("admin_%s actor=%s target=%s record=%s", kind, admin.id, target.id, record_id)


@router.delete("/users/{user_id}", status_code=204)
def delete_user(
    user_id: UUID,
    body: DeleteAccount,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
) -> None:
    target = editable_user(session, user_id, response)
    if target.is_active:
        raise HTTPException(409, "Deactivate the account before permanent deletion.")
    if str(body.confirm_email).lower() != target.email.lower():
        raise HTTPException(422, "Confirmation email does not match the account.")
    session.delete(target)
    session.commit()
    log_change("account_deleted", admin, target)


@router.patch("/users/{user_id}/profile", response_model=UserProfileResponse)
def change_profile(
    user_id: UUID,
    body: UserProfileUpdate,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
):
    target = editable_user(session, user_id, response)
    result = users.update_current_user_profile(body, target, session)
    log_change("profile_updated", admin, target)
    return result


@router.post(
    "/users/{user_id}/weight-measurements",
    status_code=201,
    response_model=WeightMeasurementResponse,
)
def add_weight(
    user_id: UUID,
    body: WeightMeasurementCreate,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
):
    target = editable_user(session, user_id, response)
    result = weights.create_weight_measurement(body, target, session)
    log_change("weight_created", admin, target, result.id)
    return result


@router.patch(
    "/users/{user_id}/weight-measurements/{record_id}", response_model=WeightMeasurementResponse
)
def edit_weight(
    user_id: UUID,
    record_id: UUID,
    body: WeightMeasurementUpdate,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
):
    target = editable_user(session, user_id, response)
    result = weights.update_weight_measurement(record_id, body, target, session)
    log_change("weight_updated", admin, target, record_id)
    return result


@router.delete("/users/{user_id}/weight-measurements/{record_id}", status_code=204)
def remove_weight(
    user_id: UUID, record_id: UUID, response: Response, session: DatabaseSession, admin: AdminUser
) -> None:
    target = editable_user(session, user_id, response)
    weights.delete_weight_measurement(record_id, target, session)
    log_change("weight_deleted", admin, target, record_id)


@router.post(
    "/users/{user_id}/daily-health-records",
    status_code=201,
    response_model=DailyHealthRecordResponse,
)
def add_diary(
    user_id: UUID,
    body: DailyHealthRecordCreate,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
):
    target = editable_user(session, user_id, response)
    result = diary.create_daily_health_record(body, target, session)
    log_change("diary_created", admin, target, result.id)
    return result


@router.patch(
    "/users/{user_id}/daily-health-records/{record_id}", response_model=DailyHealthRecordResponse
)
def edit_diary(
    user_id: UUID,
    record_id: UUID,
    body: DailyHealthRecordUpdate,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
):
    target = editable_user(session, user_id, response)
    result = diary.update_daily_health_record(record_id, body, target, session)
    log_change("diary_updated", admin, target, record_id)
    return result


@router.delete("/users/{user_id}/daily-health-records/{record_id}", status_code=204)
def remove_diary(
    user_id: UUID, record_id: UUID, response: Response, session: DatabaseSession, admin: AdminUser
) -> None:
    target = editable_user(session, user_id, response)
    diary.delete_daily_health_record(record_id, target, session)
    log_change("diary_deleted", admin, target, record_id)


@router.get("/users/{user_id}/activity-imports", response_model=ImportsPage)
def read_activity(
    user_id: UUID,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
    limit: Limit = 25,
    offset: Offset = 0,
):
    response.headers["Cache-Control"] = "no-store"
    target = selected_user(session, user_id)
    scope = ActivityImport.user_id == user_id
    rows = session.scalars(
        select(ActivityImport)
        .where(scope)
        .order_by(ActivityImport.received_at.desc(), ActivityImport.id)
        .offset(offset)
        .limit(limit)
    ).all()
    log_change("activity_read", admin, target)
    return ImportsPage(
        items=[ActivityImportResponse.model_validate(row) for row in rows],
        total=session.scalar(select(func.count()).select_from(ActivityImport).where(scope)) or 0,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/users/{user_id}/activity-imports", status_code=201, response_model=ActivityImportResponse
)
def add_activity(
    user_id: UUID,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
    file: Annotated[UploadFile, File()],
    timezone_name: Annotated[str, Form(min_length=1, max_length=64)],
):
    target = editable_user(session, user_id, response)
    result = upload_activity_csv(target, session, file, timezone_name)
    log_change("activity_imported", admin, target, result.id)
    return result


@router.delete("/users/{user_id}/activity-imports/{record_id}", status_code=204)
def remove_activity(
    user_id: UUID, record_id: UUID, response: Response, session: DatabaseSession, admin: AdminUser
) -> None:
    target = editable_user(session, user_id, response)
    batch = session.scalar(
        select(ActivityImport).where(
            ActivityImport.user_id == user_id, ActivityImport.id == record_id
        )
    )
    if batch is None:
        raise HTTPException(404, "Activity import not found.")
    session.delete(batch)
    session.commit()
    log_change("activity_deleted", admin, target, record_id)


class ImportedActivityDay(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    observation_date: date
    lightly_active_minutes: float | None
    moderately_active_minutes: float | None
    very_active_minutes: float | None
    sedentary_minutes: float | None


class ImportDaysPage(BaseModel):
    items: list[ImportedActivityDay]
    total: int
    limit: int
    offset: int


@router.get("/users/{user_id}/activity-imports/{record_id}/days", response_model=ImportDaysPage)
def read_activity_days(
    user_id: UUID,
    record_id: UUID,
    response: Response,
    session: DatabaseSession,
    admin: AdminUser,
    limit: Limit = 25,
    offset: Offset = 0,
):
    response.headers["Cache-Control"] = "no-store"
    target = selected_user(session, user_id)
    batch = session.scalar(
        select(ActivityImport).where(
            ActivityImport.user_id == user_id, ActivityImport.id == record_id
        )
    )
    if batch is None:
        raise HTTPException(404, "Activity import not found.")
    scope = (ActivityImportDay.user_id == user_id, ActivityImportDay.import_id == record_id)
    days = session.scalars(
        select(ActivityImportDay)
        .where(*scope)
        .order_by(ActivityImportDay.observation_date.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    log_change("activity_days_read", admin, target, record_id)
    return ImportDaysPage(
        items=[ImportedActivityDay.model_validate(day) for day in days],
        total=session.scalar(select(func.count()).select_from(ActivityImportDay).where(*scope))
        or 0,
        limit=limit,
        offset=offset,
    )
