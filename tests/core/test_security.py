from collections.abc import Generator
from datetime import timedelta
from uuid import uuid4

import pytest

from weight_dynamics.core.config import get_settings
from weight_dynamics.core.security import (
    TokenValidationError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


@pytest.fixture(autouse=True)
def configure_test_jwt(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    monkeypatch.setenv(
        "WEIGHT_AI_JWT_SECRET_KEY",
        "test-jwt-secret-with-more-than-32-characters",
    )
    monkeypatch.setenv(
        "WEIGHT_AI_ACCESS_TOKEN_EXPIRE_MINUTES",
        "30",
    )
    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


def test_password_is_hashed_and_verified() -> None:
    password = "Correct-Horse-Battery-Staple-42"

    first_hash = hash_password(password)
    second_hash = hash_password(password)

    assert first_hash != password
    assert first_hash != second_hash
    assert first_hash.startswith("$argon2")
    assert verify_password(password, first_hash) is True
    assert verify_password("wrong-password", first_hash) is False


def test_access_token_round_trip_returns_subject() -> None:
    user_id = uuid4()

    token = create_access_token(user_id)

    assert decode_access_token(token) == user_id


def test_expired_access_token_is_rejected() -> None:
    token = create_access_token(
        uuid4(),
        expires_delta=timedelta(seconds=-1),
    )

    with pytest.raises(
        TokenValidationError,
        match="Invalid or expired access token",
    ):
        decode_access_token(token)


def test_tampered_access_token_is_rejected() -> None:
    token = create_access_token(uuid4())
    header, payload, signature = token.split(".")

    replacement = "A" if signature[0] != "A" else "B"
    tampered_signature = replacement + signature[1:]
    tampered_token = ".".join(
        [
            header,
            payload,
            tampered_signature,
        ]
    )

    with pytest.raises(
        TokenValidationError,
        match="Invalid or expired access token",
    ):
        decode_access_token(tampered_token)
