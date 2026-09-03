from pydantic import SecretStr

from weight_dynamics.core.config import Settings


def test_security_settings_have_safe_types() -> None:
    settings = Settings(_env_file=None)

    assert isinstance(settings.jwt_secret_key, SecretStr)
    assert settings.jwt_algorithm == "HS256"
    assert settings.access_token_expire_minutes > 0


def test_security_settings_load_prefixed_environment_variables(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "WEIGHT_AI_JWT_SECRET_KEY",
        "test-secret-key-with-more-than-32-characters",
    )
    monkeypatch.setenv(
        "WEIGHT_AI_ACCESS_TOKEN_EXPIRE_MINUTES",
        "45",
    )

    settings = Settings(_env_file=None)

    assert (
        settings.jwt_secret_key.get_secret_value() == "test-secret-key-with-more-than-32-characters"
    )
    assert settings.access_token_expire_minutes == 45
