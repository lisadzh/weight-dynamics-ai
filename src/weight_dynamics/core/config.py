from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="WEIGHT_AI_",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    app_name: str = "Weight Dynamics AI API"
    app_version: str = "0.1.0"
    environment: Literal["local", "test", "production"] = "local"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    database_url: SecretStr = SecretStr(
        "postgresql+psycopg://weight_ai:replace-me@127.0.0.1:5432/weight_dynamics"
    )
    model_artifact_path: Path | None = None
    research_model_artifact_path: Path | None = None
    research_activity_model_artifact_path: Path | None = None
    jwt_secret_key: SecretStr = SecretStr(
        "replace-me-with-a-random-secret-at-least-32-characters-long"
    )
    jwt_algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: PositiveInt = 30


@lru_cache
def get_settings() -> Settings:
    """Return one immutable settings instance for the current process."""

    return Settings()
