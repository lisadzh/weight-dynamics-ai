from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from weight_dynamics.core.config import get_settings
from weight_dynamics.core.security import (
    TokenValidationError,
    decode_access_token,
)
from weight_dynamics.db.models import User
from weight_dynamics.db.session import get_db_session
from weight_dynamics.repositories import UserRepository

settings = get_settings()

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.api_v1_prefix}/auth/login",
)

DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]

AccessToken = Annotated[
    str,
    Depends(oauth2_scheme),
]


def credentials_exception() -> HTTPException:
    """Create the standard response for invalid authentication."""

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    token: AccessToken,
    session: DatabaseSession,
) -> User:
    """Decode an access token and load its active user."""

    try:
        user_id = decode_access_token(token)
    except TokenValidationError as exc:
        raise credentials_exception() from exc

    user = UserRepository(session).get_by_id(user_id)

    if user is None or not user.is_active:
        raise credentials_exception()

    return user


CurrentUser = Annotated[
    User,
    Depends(get_current_user),
]
