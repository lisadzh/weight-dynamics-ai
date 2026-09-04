from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from weight_dynamics.db.models import User


class UserRepository:
    """Provide database operations for application users."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_email(self, email: str) -> User | None:
        """Return a user with their profile by normalized email."""

        statement = select(User).options(selectinload(User.profile)).where(User.email == email)

        return self._session.scalar(statement)

    def get_by_id(self, user_id: UUID) -> User | None:
        """Return a user with their profile by identifier."""

        statement = select(User).options(selectinload(User.profile)).where(User.id == user_id)

        return self._session.scalar(statement)

    def add(self, user: User) -> User:
        """Add a user to the current transaction and flush pending SQL."""

        self._session.add(user)
        self._session.flush()

        return user
