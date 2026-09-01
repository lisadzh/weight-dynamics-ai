from weight_dynamics.core.config import Settings


def test_settings_load_prefixed_environment_variables(monkeypatch) -> None:
    """Environment variables with the project prefix should override defaults."""

    monkeypatch.setenv("WEIGHT_AI_ENVIRONMENT", "test")
    monkeypatch.setenv("WEIGHT_AI_DEBUG", "true")

    settings = Settings(_env_file=None)

    assert settings.environment == "test"
    assert settings.debug is True