from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.db.models import UserProfile
from weight_dynamics.repositories import UserRepository
from weight_dynamics.schemas import UserProfileUpdate


class UserNotFoundError(Exception):
    """Raised when the requested application user does not exist."""


class UserProfileService:
    """Coordinate personal profile updates and database transactions."""

    def __init__(
        self,
        session: Session,
        user_repository: UserRepository | None = None,
    ) -> None:
        self._session = session
        self._users = user_repository if user_repository is not None else UserRepository(session)

    def update(
        self,
        user_id: UUID,
        request: UserProfileUpdate,
    ) -> UserProfile:
        """Create or partially update a user's personal profile."""

        user = self._users.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError

        profile = user.profile

        if profile is None:
            profile = UserProfile(
                user_id=user.id,
                timezone="UTC",
            )
            user.profile = profile

        for field_name, value in request.model_dump(
            exclude_unset=True,
        ).items():
            setattr(profile, field_name, value)

        try:
            self._session.commit()
        except SQLAlchemyError:
            self._session.rollback()
            raise

        self._session.refresh(profile)

        return profile
