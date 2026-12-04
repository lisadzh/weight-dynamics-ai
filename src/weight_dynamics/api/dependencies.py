import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from weight_dynamics.core.config import get_settings
from weight_dynamics.core.security import (
    TokenValidationError,
    decode_versioned_access_token,
)
from weight_dynamics.db.models import User
from weight_dynamics.db.session import get_db_session
from weight_dynamics.modeling import (
    WeightForecastModelArtifact,
    load_weight_forecast_model_artifact,
)
from weight_dynamics.modeling.research_artifact import (
    ResearchForecastArtifact,
    load_research_artifact,
)
from weight_dynamics.repositories import UserRepository
from weight_dynamics.services.research_weight_forecast import validate_serving_research_model

logger = logging.getLogger(__name__)

settings = get_settings()

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.api_v1_prefix}/auth/login",
)

DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]

AccessToken = Annotated[
    str,
    Depends(oauth2_scheme),
]


def credentials_exception() -> HTTPException:
    """Create the standard response for invalid authentication."""

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    token: AccessToken,
    session: DatabaseSession,
) -> User:
    """Decode an access token and load its active user."""

    try:
        user_id, version = decode_versioned_access_token(token)
    except TokenValidationError as exc:
        raise credentials_exception() from exc

    user = UserRepository(session).get_by_id(user_id)

    if user is None or not user.is_active or user.access_token_version != version:
        raise credentials_exception()

    return user


@lru_cache(maxsize=1)
def _load_configured_weight_forecast_artifact(
    path: Path,
) -> WeightForecastModelArtifact:
    """Load one trusted artifact and reuse it for later requests."""

    return load_weight_forecast_model_artifact(path)


def get_weight_forecast_artifact() -> WeightForecastModelArtifact:
    """Return the configured model or report temporary unavailability."""

    artifact_path = settings.model_artifact_path

    if artifact_path is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Weight forecast model is not configured.",
        )

    try:
        return _load_configured_weight_forecast_artifact(
            artifact_path,
        )
    except Exception as exc:
        logger.exception(
            "Failed to load the configured weight forecast model artifact.",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Weight forecast model is unavailable.",
        ) from exc


WeightForecastArtifact = Annotated[
    WeightForecastModelArtifact,
    Depends(get_weight_forecast_artifact),
]


CurrentUser = Annotated[
    User,
    Depends(get_current_user),
]


@lru_cache(maxsize=1)
def _load_configured_research_artifact(path: Path) -> ResearchForecastArtifact:
    artifact = load_research_artifact(path)
    validate_serving_research_model(artifact)
    return artifact


def get_research_weight_forecast_artifact() -> ResearchForecastArtifact:
    path = settings.research_model_artifact_path
    if path is None:
        raise HTTPException(status_code=503, detail={"code": "research_model_not_configured"})
    try:
        return _load_configured_research_artifact(path)
    except Exception as exc:
        logger.exception("Failed to load the configured research forecast artifact.")
        raise HTTPException(status_code=503, detail={"code": "research_model_unavailable"}) from exc


ResearchWeightForecastArtifact = Annotated[
    ResearchForecastArtifact,
    Depends(get_research_weight_forecast_artifact),
]
