"""Separate trusted-artifact loader; it never substitutes W or the synthetic demo."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException

from weight_dynamics.core.config import get_settings
from weight_dynamics.modeling.research_artifact import (
    ResearchForecastArtifact,
    load_research_artifact,
)
from weight_dynamics.services.research_activity_forecast import validate_serving_activity_model

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_activity_artifact(path: Path) -> ResearchForecastArtifact:
    artifact = load_research_artifact(path)
    validate_serving_activity_model(artifact)
    return artifact


def get_research_activity_artifact() -> ResearchForecastArtifact:
    path = get_settings().research_activity_model_artifact_path
    if path is None:
        raise HTTPException(
            status_code=503, detail={"code": "research_activity_model_not_configured"}
        )
    try:
        return _load_activity_artifact(path)
    except Exception as exc:
        logger.exception("Failed to load the configured research activity forecast artifact.")
        raise HTTPException(
            status_code=503, detail={"code": "research_activity_model_unavailable"}
        ) from exc


ResearchActivityForecastArtifact = Annotated[
    ResearchForecastArtifact, Depends(get_research_activity_artifact)
]
