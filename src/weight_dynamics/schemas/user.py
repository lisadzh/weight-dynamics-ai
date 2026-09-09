from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)

DisplayName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100,
    ),
]

TimezoneName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=64,
    ),
]


class UserProfileCreate(BaseModel):
    """Optional profile data accepted during registration."""

    model_config = ConfigDict(extra="forbid")

    display_name: DisplayName | None = None
    birth_date: date | None = None
    biological_sex: (
        Literal[
            "female",
            "male",
            "other",
            "prefer_not_to_say",
        ]
        | None
    ) = None
    height_cm: Decimal | None = Field(
        default=None,
        ge=80,
        le=250,
        max_digits=5,
        decimal_places=2,
    )
    timezone: TimezoneName = "UTC"

    @field_validator("birth_date")
    @classmethod
    def validate_birth_date(
        cls,
        value: date | None,
    ) -> date | None:
        if value is not None and value > date.today():
            raise ValueError("Birth date cannot be in the future")

        return value

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("Unknown IANA timezone") from exc

        return value


class UserProfileUpdate(UserProfileCreate):
    """Fields accepted for a partial personal profile update."""

    @model_validator(mode="after")
    def validate_has_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("At least one profile field must be provided")

        return self


class UserRegisterRequest(BaseModel):
    """Data accepted when a new user registers."""

    email: EmailStr
    password: SecretStr = Field(
        min_length=12,
        max_length=128,
    )
    profile: UserProfileCreate | None = None

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()

        return value

    @field_validator("password")
    @classmethod
    def validate_password(
        cls,
        value: SecretStr,
    ) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Password cannot contain only whitespace")

        return value


class UserProfileResponse(UserProfileCreate):
    """Public profile fields returned by the API."""

    model_config = ConfigDict(from_attributes=True)


class UserResponse(BaseModel):
    """Public user data returned without a password hash."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
    is_active: bool
    created_at: datetime
    updated_at: datetime
    profile: UserProfileResponse | None
