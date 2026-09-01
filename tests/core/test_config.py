from weight_dynamics.core.config import Settings


def test_settings_load_prefixed_environment_variables(monkeypatch) -> None:
    """Environment variables with the project prefix should override defaults."""

    database_url = "postgresql+psycopg://test_user:test_password@localhost/test_db"

    monkeypatch.setenv("WEIGHT_AI_ENVIRONMENT", "test")
    monkeypatch.setenv("WEIGHT_AI_DEBUG", "true")
    monkeypatch.setenv("WEIGHT_AI_DATABASE_URL", database_url)

    settings = Settings(_env_file=None)

    assert settings.environment == "test"
    assert settings.debug is True
    assert settings.database_url.get_secret_value() == database_url