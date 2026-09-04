import pytest
from sqlalchemy.orm import Session

from weight_dynamics.schemas import UserRegisterRequest
from weight_dynamics.services import AuthService, InvalidCredentialsError

pytestmark = pytest.mark.integration

VALID_PASSWORD = "Correct-Horse-Battery-1!"


def test_authenticate_returns_user_for_valid_credentials(
    db_session: Session,
) -> None:
    service = AuthService(db_session)
    registered_user = service.register(
        UserRegisterRequest(
            email="login.user@example.com",
            password=VALID_PASSWORD,
        )
    )

    authenticated_user = service.authenticate(
        email=" LOGIN.USER@example.com ",
        password=VALID_PASSWORD,
    )

    assert authenticated_user.id == registered_user.id
    assert authenticated_user.email == "login.user@example.com"


def test_authenticate_rejects_wrong_password(
    db_session: Session,
) -> None:
    service = AuthService(db_session)
    service.register(
        UserRegisterRequest(
            email="wrong.password@example.com",
            password=VALID_PASSWORD,
        )
    )

    with pytest.raises(InvalidCredentialsError):
        service.authenticate(
            email="wrong.password@example.com",
            password="Definitely-Wrong-Password!",
        )


def test_authenticate_rejects_unknown_email(
    db_session: Session,
) -> None:
    service = AuthService(db_session)

    with pytest.raises(InvalidCredentialsError):
        service.authenticate(
            email="unknown@example.com",
            password=VALID_PASSWORD,
        )


def test_authenticate_rejects_inactive_user(
    db_session: Session,
) -> None:
    service = AuthService(db_session)
    user = service.register(
        UserRegisterRequest(
            email="inactive@example.com",
            password=VALID_PASSWORD,
        )
    )
    user.is_active = False
    db_session.commit()

    with pytest.raises(InvalidCredentialsError):
        service.authenticate(
            email="inactive@example.com",
            password=VALID_PASSWORD,
        )
