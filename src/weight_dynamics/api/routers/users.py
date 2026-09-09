from fastapi import APIRouter, HTTPException, status

from weight_dynamics.api.dependencies import (
    CurrentUser,
    DatabaseSession,
)
from weight_dynamics.schemas import (
    UserProfileResponse,
    UserProfileUpdate,
    UserResponse,
)
from weight_dynamics.services import (
    UserNotFoundError,
    UserProfileService,
)

router = APIRouter(
    prefix="/users",
    tags=["Users"],
)


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get the current user",
)
def read_current_user(
    current_user: CurrentUser,
) -> UserResponse:
    """Return the authenticated user's account and profile."""

    return UserResponse.model_validate(current_user)


@router.patch(
    "/me/profile",
    response_model=UserProfileResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "The authenticated user no longer exists.",
        },
    },
    summary="Update the current user's profile",
)
def update_current_user_profile(
    request: UserProfileUpdate,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> UserProfileResponse:
    """Create or partially update the authenticated user's profile."""

    try:
        profile = UserProfileService(session).update(
            current_user.id,
            request,
        )
    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        ) from exc

    return UserProfileResponse.model_validate(profile)
