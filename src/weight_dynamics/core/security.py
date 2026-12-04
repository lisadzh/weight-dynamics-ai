from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash

from weight_dynamics.core.config import get_settings

_password_hash = PasswordHash.recommended()


class TokenValidationError(ValueError):
    """Raised when an access token is invalid or expired."""


def hash_password(plain_password: str) -> str:
    """Create a secure Argon2 hash from a plaintext password."""

    return _password_hash.hash(plain_password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Check whether a plaintext password matches a stored hash."""

    return _password_hash.verify(
        plain_password,
        hashed_password,
    )


def create_access_token(
    subject: UUID,
    expires_delta: timedelta | None = None,
    *,
    access_token_version: int = 0,
) -> str:
    """Create a signed JWT access token for a user."""

    settings = get_settings()
    issued_at = datetime.now(UTC)

    if expires_delta is None:
        expires_delta = timedelta(minutes=settings.access_token_expire_minutes)

    payload = {
        "sub": str(subject),
        "ver": access_token_version,
        "type": "access",
        "iat": issued_at,
        "exp": issued_at + expires_delta,
    }

    return jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str) -> UUID:
    """Validate an access token and return its user UUID."""
    return decode_versioned_access_token(token)[0]


def decode_versioned_access_token(token: str) -> tuple[UUID, int]:
    """Validate the signed token and return its user and access generation."""

    settings = get_settings()

    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            options={
                "require": [
                    "sub",
                    "type",
                    "iat",
                    "exp",
                ]
            },
        )
    except InvalidTokenError as exc:
        raise TokenValidationError("Invalid or expired access token") from exc

    if payload.get("type") != "access":
        raise TokenValidationError("Invalid access token type")

    subject = payload.get("sub")

    if not isinstance(subject, str):
        raise TokenValidationError("Invalid access token subject")

    version = payload.get("ver", 0)  # Existing sessions belong to generation zero.
    if type(version) is not int or version < 0:
        raise TokenValidationError("Invalid access token version")

    try:
        return UUID(subject), version
    except ValueError as exc:
        raise TokenValidationError("Invalid access token subject") from exc
