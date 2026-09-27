from pathlib import Path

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


def test_model_artifact_path_is_optional(
    monkeypatch,
) -> None:
    """The API should start even when no forecast artifact is configured."""

    monkeypatch.delenv(
        "WEIGHT_AI_MODEL_ARTIFACT_PATH",
        raising=False,
    )

    settings = Settings(_env_file=None)

    assert settings.model_artifact_path is None


def test_settings_load_model_artifact_path(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """The configured trusted artifact path should become a Path object."""

    artifact_path = tmp_path / "weight_forecast.joblib"
    monkeypatch.setenv(
        "WEIGHT_AI_MODEL_ARTIFACT_PATH",
        str(artifact_path),
    )

    settings = Settings(_env_file=None)

    assert settings.model_artifact_path == artifact_path
