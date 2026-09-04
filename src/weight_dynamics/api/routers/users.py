from fastapi import APIRouter, status

from weight_dynamics.api.dependencies import CurrentUser
from weight_dynamics.schemas import UserResponse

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
