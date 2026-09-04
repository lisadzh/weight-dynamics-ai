from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from weight_dynamics.core.security import hash_password, verify_password
from weight_dynamics.db.models import User, UserProfile
from weight_dynamics.repositories import UserRepository
from weight_dynamics.schemas import UserRegisterRequest

EMAIL_UNIQUE_CONSTRAINT = "ix_users_email"

DUMMY_PASSWORD_HASH = hash_password(
    "dummy-password-used-only-for-timing-protection",
)


class EmailAlreadyRegisteredError(Exception):
    """Raised when registration uses an email that already exists."""


class InvalidCredentialsError(Exception):
    """Raised when credentials cannot authenticate an active user."""


class AuthService:
    """Coordinate user registration and authentication business rules."""

    def __init__(
        self,
        session: Session,
        user_repository: UserRepository | None = None,
    ) -> None:
        self._session = session
        self._users = user_repository if user_repository is not None else UserRepository(session)

    def register(self, request: UserRegisterRequest) -> User:
        """Register a user and commit the completed database transaction."""

        email = str(request.email)

        if self._users.get_by_email(email) is not None:
            raise EmailAlreadyRegisteredError

        profile = None

        if request.profile is not None:
            profile = UserProfile(**request.profile.model_dump())

        user = User(
            email=email,
            password_hash=hash_password(
                request.password.get_secret_value(),
            ),
            profile=profile,
        )

        try:
            self._users.add(user)
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()

            if self._is_email_unique_violation(exc):
                raise EmailAlreadyRegisteredError from exc

            raise

        return user

    def authenticate(
        self,
        email: str,
        password: str,
    ) -> User:
        """Authenticate an active user using an email and password."""

        normalized_email = email.strip().lower()
        user = self._users.get_by_email(normalized_email)

        password_hash = user.password_hash if user is not None else DUMMY_PASSWORD_HASH
        password_is_valid = verify_password(
            password,
            password_hash,
        )

        if user is None or not password_is_valid or not user.is_active:
            raise InvalidCredentialsError

        return user

    @staticmethod
    def _is_email_unique_violation(error: IntegrityError) -> bool:
        """Detect a concurrent registration conflict for the email index."""

        diagnostic = getattr(error.orig, "diag", None)
        constraint_name = getattr(diagnostic, "constraint_name", None)

        return constraint_name == EMAIL_UNIQUE_CONSTRAINT
