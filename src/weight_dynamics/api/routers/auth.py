from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from weight_dynamics.api.dependencies import DatabaseSession
from weight_dynamics.core.config import get_settings
from weight_dynamics.core.security import create_access_token
from weight_dynamics.schemas import (
    TokenResponse,
    UserRegisterRequest,
    UserResponse,
)
from weight_dynamics.services import (
    AuthService,
    EmailAlreadyRegisteredError,
    InvalidCredentialsError,
)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)

settings = get_settings()


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: {
            "description": "A user with this email already exists.",
        },
    },
    summary="Register a new user",
)
def register_user(
    request: UserRegisterRequest,
    session: DatabaseSession,
) -> UserResponse:
    """Create an account and optional personal profile."""

    try:
        user = AuthService(session).register(request)
    except EmailAlreadyRegisteredError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already registered.",
        ) from exc

    return UserResponse.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "The email or password is incorrect.",
        },
    },
    summary="Authenticate a user",
)
def login_user(
    form_data: Annotated[
        OAuth2PasswordRequestForm,
        Depends(),
    ],
    session: DatabaseSession,
) -> TokenResponse:
    """Authenticate a user and return a bearer access token."""

    try:
        user = AuthService(session).authenticate(
            email=form_data.username,
            password=form_data.password,
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return TokenResponse(
        access_token=create_access_token(user.id, access_token_version=user.access_token_version),
        expires_in=settings.access_token_expire_minutes * 60,
    )
