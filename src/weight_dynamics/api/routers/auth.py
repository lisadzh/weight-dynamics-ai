from fastapi import APIRouter, HTTPException, status

from weight_dynamics.api.dependencies import DatabaseSession
from weight_dynamics.schemas import UserRegisterRequest, UserResponse
from weight_dynamics.services import AuthService, EmailAlreadyRegisteredError

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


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
